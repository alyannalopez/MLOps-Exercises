"""Grounded question answering over the RAG knowledge base (M1-H).

Connects the full chain:

    user question -> hybrid retrieval -> evidence selection
                  -> LLM context construction -> answer generation
                  -> citation output

Design principles
  * Evidence-grounded: the LLM is instructed to answer ONLY from the
    retrieved passages. It is told to abstain when the evidence is
    insufficient, so it does not fall back on pretrained knowledge.
  * Traceable citations: every citation is built from the actual
    retrieved chunks (source, page, section, asset_id, chunk_id). The
    service never invents a source, page, or section.
  * Transparent conflicts: when the retrieved evidence disagrees, the
    answer surfaces the conflict rather than silently picking one side.
  * Distinction of provenance: the answer separates document-supported
    facts from any external inference the model adds.
  * Pluggable LLM: uses a minimal async callable so the production path
    can use OpenRouter while tests inject a deterministic stub. No mock
    retrieval behaviour lives in the production path.

The service is transport-independent: it publishes events to the
EventBus (so terminal + WebSocket subscribers both receive them) and
returns a structured Answer. It knows nothing about the terminal or the
WebSocket layer.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Protocol

from app.events import (
    AssistantResponseEndEvent,
    AssistantResponseStartEvent,
    CitationEvent,
    ErrorEvent,
    EventBus,
)
from app.rag.retriever import HybridRetriever, RetrievalResult

log = logging.getLogger("beshie.rag.qa")


# ---------------------------------------------------------------------------
# LLM abstraction
# ---------------------------------------------------------------------------

class LLMCaller(Protocol):
    """Minimal async LLM interface: messages -> completion text."""

    async def __call__(self, messages: list[dict[str, str]]) -> str: ...


class LLMProviderError(Exception):
    """Typed failure from an LLM provider.

    ``category`` is one of:
      * "auth"         — bad/missing credentials (401/403)
      * "quota"        — account out of credit / quota exceeded (402, or
                         provider quota errors)
      * "rate_limit"   — throttled (429)
      * "unavailable"  — provider down, network failure, timeout, 5xx
      * "bad_response" — the provider answered but the payload was unusable

    The message is safe to surface to the user (no keys, no internals).
    Grounded QA NEVER falls back to an ungrounded LLM on these errors —
    it reports the failure instead.
    """

    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category
        self.message = message


def _classify_http_error(status_code: int, body: str = "") -> LLMProviderError:
    """Map an HTTP error status to a typed LLMProviderError."""
    lowered = body.lower()
    if status_code in (401, 403):
        return LLMProviderError(
            "auth",
            "The LLM provider rejected the API key (authentication error). "
            "Check the provider credentials in the configuration.",
        )
    if status_code == 402 or "credit" in lowered or "quota" in lowered:
        return LLMProviderError(
            "quota",
            "The LLM provider reports no remaining credit or quota. "
            "Top up the provider account or switch providers.",
        )
    if status_code == 429 or "rate" in lowered:
        return LLMProviderError(
            "rate_limit",
            "The LLM provider is rate-limiting requests. Try again shortly.",
        )
    if status_code >= 500:
        return LLMProviderError(
            "unavailable",
            f"The LLM provider is unavailable (HTTP {status_code}). Try again shortly.",
        )
    return LLMProviderError(
        "unavailable",
        f"The LLM provider returned an error (HTTP {status_code}).",
    )


class ChatCompletionsCaller:
    """LLM caller for any OpenAI-compatible chat-completions endpoint.

    OpenRouter is one such endpoint; so are OpenAI itself, Groq, Together,
    LM Studio, llama.cpp server, Ollama (with /v1), vLLM, etc. Selecting a
    provider is purely configuration (base URL + key + model) — no code
    changes are needed in GroundedQAService.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "openai/gpt-4o-mini",
        *,
        temperature: float = 0.2,
        max_tokens: int = 400,
        base_url: str = "https://openrouter.ai/api/v1",
        timeout_s: float = 60.0,
        provider_name: str = "OpenRouter",
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._base_url = base_url.rstrip("/")
        self._timeout_s = timeout_s
        self.provider_name = provider_name

    async def __call__(self, messages: list[dict[str, str]]) -> str:
        import httpx

        if not self._api_key:
            raise LLMProviderError(
                "auth",
                f"No API key is configured for the {self.provider_name} provider.",
            )

        payload = {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        try:
            async with httpx.AsyncClient(timeout=self._timeout_s) as client:
                resp = await client.post(
                    f"{self._base_url}/chat/completions",
                    json=payload,
                    headers=headers,
                )
        except httpx.TimeoutException as exc:
            raise LLMProviderError(
                "unavailable",
                f"The LLM provider ({self.provider_name}) did not respond in time.",
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMProviderError(
                "unavailable",
                f"Could not reach the LLM provider ({self.provider_name}).",
            ) from exc

        if resp.status_code >= 400:
            raise _classify_http_error(resp.status_code, resp.text[:500])

        try:
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMProviderError(
                "bad_response",
                f"The LLM provider ({self.provider_name}) returned an unusable response.",
            ) from exc


class OpenRouterCaller(ChatCompletionsCaller):
    """Production LLM caller backed by the OpenRouter chat-completions API.

    Kept as the default provider. Uses the existing OpenRouter
    configuration (api_key, model, temperature). No streaming — a single
    grounded answer is requested.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "openai/gpt-4o-mini",
        *,
        temperature: float = 0.2,
        max_tokens: int = 400,
        base_url: str = "https://openrouter.ai/api/v1",
        timeout_s: float = 60.0,
    ) -> None:
        super().__init__(
            api_key,
            model,
            temperature=temperature,
            max_tokens=max_tokens,
            base_url=base_url,
            timeout_s=timeout_s,
            provider_name="OpenRouter",
        )


def build_llm_caller(
    cfg: Any,
    *,
    temperature: float = 0.2,
    max_tokens: int | None = None,
    timeout_s: float = 60.0,
) -> LLMCaller:
    """Build the configured LLM caller from application config.

    Provider selection is environment-driven (see Config):
      * BESHIE_LLM_PROVIDER=openrouter (default)
          -> OpenRouter, key from OPENROUTER_API_KEY.
      * BESHIE_LLM_PROVIDER=openai_compatible (or any other value)
          -> any OpenAI-compatible hosted provider or local model server
             (LM Studio, Ollama /v1, vLLM, Groq, Together, ...), selected by
             BESHIE_LLM_BASE_URL + BESHIE_LLM_API_KEY (falls back to
             OPENROUTER_API_KEY) + BESHIE_LLM_MODEL.

    GroundedQAService is unchanged either way — it only sees LLMCaller.
    """
    tokens = max_tokens if max_tokens is not None else cfg.qa_max_tokens
    provider = (getattr(cfg, "llm_provider", "") or "openrouter").lower()

    if provider == "openrouter":
        return OpenRouterCaller(
            cfg.openrouter_api_key,
            cfg.llm_model,
            temperature=temperature,
            max_tokens=tokens,
            base_url=getattr(cfg, "llm_base_url", "") or "https://openrouter.ai/api/v1",
            timeout_s=timeout_s,
        )

    # Any other provider: OpenAI-compatible endpoint from config.
    base_url = getattr(cfg, "llm_base_url", "") or ""
    if not base_url:
        raise LLMProviderError(
            "unavailable",
            f"LLM provider '{provider}' requires BESHIE_LLM_BASE_URL to be set "
            "(an OpenAI-compatible /v1 endpoint).",
        )
    api_key = getattr(cfg, "llm_api_key", "") or cfg.openrouter_api_key
    return ChatCompletionsCaller(
        api_key,
        cfg.llm_model,
        temperature=temperature,
        max_tokens=tokens,
        base_url=base_url,
        timeout_s=timeout_s,
        provider_name=provider,
    )


# ---------------------------------------------------------------------------
# Answer model
# ---------------------------------------------------------------------------

@dataclass
class Citation:
    """A traceable citation for a piece of evidence."""
    source: str = ""
    page: int = 0
    section: str = ""
    asset_id: str = ""
    chunk_id: str = ""
    quote: str = ""
    score: float = 0.0

    def to_event(self) -> CitationEvent:
        return CitationEvent(
            source_type="document",
            source_name=self.source,
            page=str(self.page) if self.page else "",
            section=self.section,
            asset_id=self.asset_id,
            chunk_id=self.chunk_id,
            quote=self.quote,
            confidence=self.score,
        )

    def render(self) -> str:
        parts = [self.source]
        if self.page:
            parts.append(f"p.{self.page}")
        if self.section:
            parts.append(f"\u00a7 {self.section}")
        if self.asset_id:
            parts.append(self.asset_id)
        return " \u2014 ".join(p for p in parts if p)


@dataclass
class Answer:
    """Result of a grounded question-answering call."""
    question: str
    answer_text: str
    citations: list[Citation] = field(default_factory=list)
    grounded: bool = True          # False => abstained (insufficient evidence)
    abstained: bool = False
    conflict: bool = False
    retrieval_time_ms: float = 0.0
    total_time_ms: float = 0.0
    evidence: list[RetrievalResult] = field(default_factory=list)

    @property
    def display(self) -> str:
        """Human-readable answer with citations appended."""
        if self.abstained:
            return self.answer_text
        lines = [self.answer_text]
        if self.citations:
            lines.append("")
            lines.append("Sources:")
            for i, c in enumerate(self.citations, 1):
                line = f"  [{i}] {c.render()}"
                if c.quote:
                    line += f"  \u201c{c.quote}\u201d"
                lines.append(line)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------

_ABSTAIN_MARKERS = (
    "insufficient",
    "not enough",
    "cannot be answered",
    "no information",
    "no evidence",
    "not mentioned",
    "does not contain",
    "cannot determine",
    "not provided",
    "i don't have",
    "i cannot",
    "no relevant",
)

_SYSTEM_TEMPLATE = (
    "You are {name}, a research assistant. You answer questions STRICTLY "
    "from the evidence passages below. Rules:\n"
    "  1. Base every factual statement on the provided evidence. Do not use "
    "pretrained knowledge to fill gaps.\n"
    "  2. If the evidence is insufficient to answer, respond with exactly "
    "'INSUFFICIENT EVIDENCE' followed by one short sentence explaining what "
    "is missing. Do not guess.\n"
    "  3. If the evidence contains conflicting statements, present BOTH "
    "sides and say the sources disagree.\n"
    "  4. Keep the answer concise (2-4 sentences).\n"
    "  5. Distinguish facts taken from the documents from any inference you "
    "make (mark inferences with '(inferred)').\n\n"
    "Evidence passages:\n{context}"
)


class GroundedQAService:
    """Answer questions grounded in the knowledge base with citations."""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm: LLMCaller,
        bus: EventBus | None = None,
        *,
        top_k: int = 5,
        min_score: float = 0.10,
        max_context_chars: int = 4000,
        assistant_name: str = "Beshie",
    ) -> None:
        self._retriever = retriever
        self._llm = llm
        self._bus = bus
        self._top_k = top_k
        self._min_score = min_score
        self._max_context_chars = max_context_chars
        self._assistant_name = assistant_name

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def answer(
        self,
        question: str,
        *,
        context_id: str = "",
        source_filter: str | None = None,
    ) -> Answer:
        """Run the full grounded QA pipeline for a single question.

        Args:
            question: The user's question.
            context_id: Opaque id for tracing/cancellation.
            source_filter: Optional exact source path to restrict retrieval
                to (e.g. a document the user explicitly named). When set,
                only chunks from that source are considered. This fixes the
                case where a generic phrasing ("summarize the meeting notes")
                would otherwise retrieve the wrong documents.
        """
        t0 = time.perf_counter()

        # 1. Retrieve evidence
        response = await self._retriever.retrieve(
            question,
            top_k=self._top_k,
            min_score=self._min_score,
            source_filter=source_filter,
        )
        evidence = [r for r in response.results if r.score >= self._min_score]

        # 2. Insufficient evidence -> abstain (do NOT call the LLM)
        if not evidence:
            abstain = Answer(
                question=question,
                answer_text=(
                    "I could not find sufficient evidence in the ingested "
                    "documents to answer this. Try rephrasing, or ingest the "
                    "relevant document first."
                ),
                grounded=False,
                abstained=True,
                retrieval_time_ms=response.retrieval_time_ms,
                total_time_ms=(time.perf_counter() - t0) * 1000,
            )
            await self._emit(abstain, context_id)
            return abstain

        # 3. Build the LLM context from the ACTUAL retrieved evidence
        context = self._format_context(evidence)

        # 4. Generate the answer
        system = _SYSTEM_TEMPLATE.format(
            name=self._assistant_name, context=context
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ]
        llm_failed = False
        llm_error: Exception | None = None
        try:
            raw = await self._llm(messages)
        except Exception as e:  # network / API failure (incl. LLMProviderError)
            log.warning("LLM call failed: %s", e)
            llm_failed = True
            llm_error = e
            category = getattr(e, "category", "")
            detail = getattr(e, "message", None) or str(e)
            if category == "quota":
                detail += " (Document grounding requires the LLM; no ungrounded fallback is attempted.)"
            if category == "auth":
                detail += " (Authentication error \u2014 check the provider credentials.)"
            raw = (
                f"(Answer generation failed: {detail} "
                "The retrieved evidence is shown below.)"
            )

        # 5. Detect abstention and conflict in the model output
        lowered = raw.lower()
        model_abstained = (
            "insufficient evidence" in lowered
            or any(m in lowered for m in _ABSTAIN_MARKERS)
        )
        conflict = (
            "disagree" in lowered
            or "conflict" in lowered
            or "however, the other" in lowered
            or "both sources" in lowered
        )

        answer = Answer(
            question=question,
            answer_text=raw,
            citations=self._build_citations(evidence),
            grounded=not model_abstained and not llm_failed,
            abstained=model_abstained or llm_failed,
            conflict=conflict,
            retrieval_time_ms=response.retrieval_time_ms,
            total_time_ms=(time.perf_counter() - t0) * 1000,
            evidence=evidence,
        )
        await self._emit(answer, context_id)
        if llm_failed:
            # Surface the provider failure on the bus as well (terminal /
            # WebSocket / ops visibility), independent of the spoken form.
            await self._emit_llm_error(llm_error)
        return answer

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _format_context(self, evidence: list[RetrievalResult]) -> str:
        """Format retrieved evidence as numbered, cited passages."""
        parts: list[str] = []
        total = 0
        for i, r in enumerate(evidence, 1):
            cite_bits = [r.source]
            if r.page:
                cite_bits.append(f"p.{r.page}")
            if r.section:
                cite_bits.append(f"\u00a7 {r.section}")
            if r.metadata.get("asset_id"):
                cite_bits.append(r.metadata["asset_id"])
            cite = " \u2014 ".join(c for c in cite_bits if c)
            entry = f"[{i}] ({cite})\n{r.text}"
            if total + len(entry) > self._max_context_chars:
                break
            parts.append(entry)
            total += len(entry)
        return "\n\n".join(parts)

    def _build_citations(self, evidence: list[RetrievalResult]) -> list[Citation]:
        """Build citations ONLY from the retrieved evidence (no invention)."""
        citations: list[Citation] = []
        seen: set[str] = set()
        for r in evidence:
            # De-duplicate by (source, page, section, chunk_id)
            key = (r.source, r.page, r.section, r.chunk_id)
            if key in seen:
                continue
            seen.add(key)
            quote = r.text.strip().replace("\n", " ")
            if len(quote) > 160:
                quote = quote[:157] + "\u2026"
            citations.append(
                Citation(
                    source=r.source,
                    page=r.page,
                    section=r.section,
                    asset_id=r.metadata.get("asset_id", ""),
                    chunk_id=r.chunk_id,
                    quote=quote,
                    score=r.score,
                )
            )
        return citations

    async def _emit(self, answer: Answer, context_id: str) -> None:
        """Publish answer + citation events to the bus (if present)."""
        if self._bus is None:
            return
        try:
            await self._bus.publish(
                AssistantResponseStartEvent(context_id=context_id)
            )
            await self._bus.publish(
                AssistantResponseEndEvent(
                    text=answer.display,
                    context_id=context_id,
                    latency_ms=answer.total_time_ms,
                )
            )
            for c in answer.citations:
                await self._bus.publish(c.to_event())
        except Exception as e:
            log.debug("failed to emit QA events: %s", e)

    async def _emit_llm_error(self, err: Exception) -> None:
        """Publish an ErrorEvent for a provider failure during generation.

        The answer text already reports the failure to the user; this gives
        the terminal / WebSocket / ops subscribers a typed, machine-readable
        signal. Never raises.
        """
        if self._bus is None:
            return
        try:
            category = getattr(err, "category", "") or "unknown"
            await self._bus.publish(
                ErrorEvent(
                    message=str(getattr(err, "message", None) or err),
                    error_type=f"llm_{category}" if category else "llm_provider",
                    fatal=False,
                    component="grounded_qa",
                )
            )
        except Exception as e:
            log.debug("failed to emit LLM error event: %s", e)
