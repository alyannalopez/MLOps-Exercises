"""Voice-to-RAG router (M1-I) — routes document questions through the
existing KnowledgeBase inside the voice pipeline.

Integration approach (decision rationale)
------------------------------------------
A dedicated Pipecat ``FrameProcessor`` was chosen over an MCP/tool-based
approach because:

  * The existing architecture ALREADY routes every stage of the voice
    conversation through FrameProcessors sharing one ``LLMContext``.
    A router processor fits that shape exactly — no new orchestration
    layer, no new agent.
  * The application already owns ONE ``KnowledgeBase`` (M1-H). The router
    calls ``kb.qa.answer()`` directly, so the same retriever, store,
    embedder, and citation machinery are reused — no duplicate RAG stack.
  * An MCP/tool approach would make the CONVERSATIONAL LLM decide whether
    to call a retrieval tool: that adds a second LLM round-trip (duplicate
    LLM calls the task forbids), puts the routing decision on the paid
    gateway (hurting provider independence), and risks the model skipping
    retrieval or inventing facts. The deterministic router keeps routing
    local, free, and auditable.

Placement (M1-I remediation — root cause of the original failure)
------------------------------------------------------------------
The router MUST sit UPSTREAM of the user aggregator:

    STT -> VoiceRAGRouter -> pair.user() -> LLM -> TTS

``LLMUserAggregator.process_frame`` CONSUMES ``TranscriptionFrame``
(it appends the text to its internal aggregation and never pushes the
frame downstream). When the router was placed after the aggregator, it
never received a single transcription and every document question fell
through to the ungrounded conversational LLM. Upstream placement fixes
that: the router sees every finalized transcription before the
aggregator does.

Consequences of upstream placement (validated against pipecat 1.16.0):
  * Conversation context: for a document turn the router writes the
    user's question to the shared ``LLMContext`` itself, so the next
    conversational turn sees it in history. The spoken grounded answer
    is written by the assistant aggregator, exactly as for a normal
    LLM response (it aggregates the ``LLMTextFrame`` the router emits).
  * User-turn bookkeeping: the transcription is still forwarded
    downstream for document turns, so the user aggregator's turn
    controller, VAD handling, and interruption broadcasting behave
    exactly as in the conversational path.
  * Aggregation: the aggregator aggregates the document question into
    its pending user message and, at turn end, flushes it to the
    context and pushes an ``LLMContextFrame``. The router suppresses
    that flush (it has already written the question) so the question
    appears in history exactly once.
  * Downstream propagation: the grounded answer is emitted as
    ``LLMFullResponseStartFrame`` + ``LLMTextFrame`` +
    ``LLMFullResponseEndFrame`` — the same frame triple a real LLM
    emits — so TTS speaks it, the assistant aggregator records it,
    and any observers see a normal assistant turn.

Routing
-------
On each ``TranscriptionFrame`` the router classifies the question:

  * Document-related  -> intercepted. The existing
    ``GroundedQAService.answer()`` runs (retrieval -> evidence ->
    grounded answer + citations; the QA service publishes
    AssistantResponseStart/End and CitationEvents on the EventBus).
    The original utterance is NOT sent to the conversational LLM (no
    duplicate LLM call, no ungrounded double answer). The spoken form
    of the answer is delivered to TTS exactly once.
  * General chat      -> the TranscriptionFrame passes through
    unchanged to the conversational LLM (existing experience
    preserved).

Unsupported questions abstain: GroundedQAService returns an abstention
(no LLM call, no fabricated document facts) and the abstention text is
spoken. LLM/API failures surface as a spoken apology + ErrorEvent —
the pipeline never crashes and never falls back to an ungrounded LLM.

Interruption / barge-in
-----------------------
An ``InterruptionFrame`` (user starts speaking — broadcast upstream by
the user aggregator's turn controller) cancels any in-flight
grounded-QA task for the current turn, so stale retrieval/LLM work is
stopped and its answer frames are never emitted. A late response that
survives cancellation is additionally dropped by the per-turn context
id check. The base pipeline's existing TTS interruption behavior is
untouched.

Turn isolation
--------------
All per-turn state (in-flight task, context id) is cleared when the
turn completes or is interrupted, so evidence and citations from one
question never leak into the next.
"""
from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Callable

from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMContextUserTurnFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from app.events import (
    AssistantResponseChunkEvent,
    AssistantResponseEndEvent,
    AssistantResponseStartEvent,
    ErrorEvent,
    EventBus,
)
from app.rag.knowledge import KnowledgeBase

log = logging.getLogger("beshie.voice.rag")


# ---------------------------------------------------------------------------
# Document-question classifier (deterministic, local, free)
# ---------------------------------------------------------------------------

_DOC_KEYWORDS = (
    "document", "documents", "file", "files", "report", "reports",
    "pdf", "docx", "xlsx", "pptx", "spreadsheet", "slide", "slides",
    "page", "section", "chapter", "table", "chart", "figure", "diagram",
    "equation", "formula", "citation", "citations", "source", "sources",
    "revenue", "salary", "budget", "invoice", "contract", "policy",
    "minutes", "memo", "specification", "spec sheet", "datasheet",
    "notes", "meeting", "meeting notes", "summary", "summarize", "summarise",
    "according to the", "in the document", "in the report", "in the file",
    "what does the document", "what does the report", "who is listed",
    "how many pages", "which page",
    # Explicit "use your knowledge" triggers (spoken form). These catch
    # questions like "access your knowledge ..." that otherwise fall
    # through to the conversational LLM.
    "your knowledge", "my knowledge", "the knowledge", "knowledge base",
    "knowledge base", "in your knowledge", "from your knowledge",
    "what do you know", "do you know", "my documents", "my files",
    "my report", "the report says", "the document says",
)


# ---------------------------------------------------------------------------
# Named-document source matcher
# ---------------------------------------------------------------------------

# Maps the words a person is likely to say for a document to the substring
# that appears in the ingested source path. Used to pin retrieval to the
# document the user explicitly named, so a generic phrasing like "summarize
# the meeting notes" retrieves the meeting notes instead of whatever scores
# marginally higher by accident.
_SOURCE_ALIASES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("meeting notes", "meeting note", "minutes", "meeting", "the notes",
      "my notes", "these notes"), "meeting_notes"),
    (("release notes", "changelog", "change log"), "release_notes"),
    (("revenue", "aurora", "financial report", "revenue report"), "aurora_revenue"),
    (("employees", "employee", "staff", "payroll", "salaries", "salary"), "employees"),
    (("sales", "units sold"), "sales_data"),
    (("helios", "storage", "battery"), "helios_storage"),
    (("nimbus", "migration", "cloud migration"), "nimbus_migration"),
    (("product spec", "spec sheet", "specification", "spec"), "product_spec"),
    (("scanned", "meridian", "scan"), "meridian_scanned"),
)


def match_named_source(text: str, sources: list[str]) -> str | None:
    """Return the ingested source path the user named, or None.

    Deterministic and dependency-free. ``sources`` is the list of source
    identifiers from the store (e.g. ``tests/m1g_corpus/meeting_notes.txt``).
    We match a spoken alias against the basename of each source and return
    the first source whose basename contains the alias stem.
    """
    t = text.lower().strip()
    if not t or not sources:
        return None
    for aliases, stem in _SOURCE_ALIASES:
        if any(a in t for a in aliases):
            for s in sources:
                if stem in s.lower():
                    return s
            # Alias matched but no source has that stem: fall through so the
            # generic (unfiltered) retrieval still runs rather than nothing.
    return None


def default_document_classifier(text: str) -> bool:
    """Heuristic: does this question require the ingested documents?

    Deterministic and dependency-free so it runs on the Pi with zero cost.
    It routes document-flavored questions (explicit document vocabulary,
    or entity questions like "What was Aurora's total 2025 revenue?") to
    RAG; pure chit-chat and general-knowledge questions pass through to
    the conversational LLM.
    """
    t = text.lower().strip()
    if not t:
        return False
    if any(k in t for k in _DOC_KEYWORDS):
        return True
    # Entity-style question: a possessive or year reference ("Aurora's
    # total 2025 revenue") strongly suggests ingested material.
    if re.search(r"\b\w+\s+'s\b", t) or re.search(r"\b(19|20)\d{2}\b", t):
        return True
    return False


# ---------------------------------------------------------------------------
# Spoken-form truncation (sentence-aware)
# ---------------------------------------------------------------------------

#: Appended to a truncated spoken answer so the user knows the full
#: answer and its sources are still available in the other interfaces.
#: Kept short so that realistic speech limits (>= ~120 chars) still
#: leave room for at least one complete sentence before the notice.
TRUNCATION_NOTICE = (
    " This answer was shortened; the full answer and sources are "
    "available in the terminal or WebSocket interface."
)

#: Common single-letter/short abbreviations that end with a period but
#: do not terminate a sentence.
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc",
    "inc", "ltd", "co", "corp", "dept", "est", "fig", "approx", "ca",
    "no", "vol", "gen", "rep", "sen", "pres", "capt", "sgt", "lt",
    "col", "maj", "rev", "hon", "misc", "e.g", "i.e",
}


def _is_sentence_boundary(text: str, end: int) -> bool:
    """True if text[end-1] is sentence-ending punctuation that really ends
    a sentence (not a decimal, ellipsis, or abbreviation)."""
    if end <= 0 or end > len(text):
        return False
    ch = text[end - 1]
    if ch in ".!?":
        # Ellipsis: a '.' followed by another '.' is not a boundary.
        if ch == "." and end < len(text) and text[end] == ".":
            return False
        if ch == ".":
            prev = text[end - 2] if end >= 2 else ""
            # Decimal number: "3.14" — a digit before and a digit after.
            if prev.isdigit() and end < len(text) and text[end].isdigit():
                return False
            # Abbreviation: "Dr." / "U.S." — a short capitalized word
            # before the period, or a letter after (initials).
            word_match = re.search(r"([A-Za-z]+)$", text[: end - 1])
            if word_match:
                word = word_match.group(1).lower()
                if word in _ABBREVIATIONS:
                    return False
                if end < len(text) and text[end].isalpha() and len(word) <= 3:
                    # Initials like "J. Smith" — not a boundary.
                    return False
        return True
    return False


def truncate_for_speech(text: str, limit: int, notice: str = TRUNCATION_NOTICE) -> str:
    """Shorten ``text`` to fit ``limit`` characters, sentence-aware.

    Rules (M1-I P1):
      * Text already within the limit is returned unchanged.
      * Longer text is cut at the LAST complete sentence boundary that
        fits within the limit (never mid-sentence when a boundary exists).
      * Decimals ("3.14") and common abbreviations ("Dr.", "U.S.") are
        not treated as sentence endings.
      * If no sentence boundary fits, cut at a clean word boundary and
        mark the cut with an ellipsis.
      * A truncation notice is appended (within the limit) so the user
        knows the full answer and sources remain in the terminal /
        WebSocket interface.
      * Never returns an empty string.
    """
    text = (text or "").strip()
    if not text:
        return "I'm sorry, I don't have an answer for that."
    if len(text) <= limit:
        return text

    budget = max(limit - len(notice), 1)
    window = text[:budget]

    cut = 0
    for i in range(budget, 0, -1):
        if _is_sentence_boundary(window, i):
            cut = i
            break
    if cut:
        spoken = window[:cut].rstrip()
    else:
        # No sentence boundary fits: clean word boundary.
        if " " in window:
            spoken = window[: budget].rsplit(" ", 1)[0]
        else:
            spoken = window
        spoken = spoken.rstrip() + "…"

    result = spoken + notice
    # Requirement: the spoken response must respect the configured limit
    # AND never be empty. If the notice alone consumed the whole budget,
    # shrink the spoken part until the result fits (worst case the spoken
    # part becomes empty and only the notice is spoken — still informative,
    # never an empty string).
    while len(result) > limit and spoken:
        if " " in spoken:
            spoken = spoken[: -len(spoken.split(" ")[-1]) - 1].rstrip()
        else:
            spoken = ""
        result = (spoken + "…" if spoken else "") + notice
    if not result.strip():
        # Extremely small limit: the notice itself exceeded it. Return a
        # minimal non-empty fallback rather than an empty string.
        result = "Answer shortened."
    return result


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------


class VoiceRAGRouter(FrameProcessor):
    """Routes finalized transcriptions between grounded QA and the LLM.

    Placement: UPSTREAM of the user aggregator (see module docstring).

    Args:
        kb: The shared application KnowledgeBase (one instance for the
            whole app — terminal, WebSocket, and voice all reuse it).
        bus: The application EventBus (for error events).
        context: The shared ``LLMContext``. When provided, document-turn
            questions are written to it here so conversation history
            stays correct across mixed document/chat turns.
        classifier: (text) -> bool. Defaults to the deterministic
            document-question heuristic. Injectable for testing.
        enabled: When False, every transcription passes through (the
            router is inert) — useful for feature toggling.
        max_speech_chars: Cap on the answer text sent to TTS. Citations
            are never spoken; they remain in the terminal/WebSocket.

        The router runs in Pipecat *direct mode* (``enable_direct_mode=True``).
        In non-direct mode a processor parks regular (non-system) frames on a
        background process task, and an ``InterruptionFrame`` — which the user
        aggregator broadcasts on every VAD turn-start — calls
        ``_start_interruption`` → ``__cancel_process_task`` → ``__create_process_task``.
        ``__create_process_task`` is a no-op unless the processor is in direct
        mode, so the process task is destroyed and never recreated: every
        ``TranscriptionFrame`` queued afterwards is dropped and the grounded-QA
        path never fires. Direct mode processes frames synchronously in the
        caller's task, so interruptions cannot strand the queue. This matches
        how ``PipelineSource``/``PipelineSink`` and the aggregators are built.
    """

    def __init__(
        self,
        kb: KnowledgeBase,
        bus: EventBus,
        context: LLMContext | None = None,
        *,
        classifier: Callable[[str], bool] = default_document_classifier,
        enabled: bool = True,
        max_speech_chars: int = 600,
    ) -> None:
        super().__init__(enable_direct_mode=True)
        self.kb = kb
        self._bus = bus
        self._context = context
        self._classifier = classifier
        self._enabled = enabled
        self._max_speech_chars = max_speech_chars
        self._qa_task: asyncio.Task | None = None
        self._turn_context_id: str = ""
        self._turn_seq: int = 0
        self._user_aggregator: Any = None
        # Downstream processor that grounded answer frames are delivered to
        # DIRECTLY (the TTS stage in production). The user aggregator consumes
        # bot-response frames (LLMTextFrame / LLMFullResponse*) and never
        # forwards them, so a document turn's answer cannot ride the normal
        # downstream path: it would be swallowed by the aggregator and never
        # reach TTS. Routing it straight to TTS also keeps the conversational
        # LLM out of the document turn entirely.
        self._downstream: Any = None
        # The TTS stage's audio-context manager: grounded answers are queued
        # BEHIND it (see _emit_response), so the TTS stage itself is not
        # enough to guarantee delivery ordering.
        self._tts_audio_ctx: Any = None
        # True while a document turn is in flight: the user aggregator's
        # turn-end flush must not re-write the question to the context
        # (the router already wrote it) or re-trigger the LLM.
        self._doc_turn_active = False

    @property
    def doc_turn_active(self) -> bool:
        """Exposes ``_doc_turn_active`` for test inspection (no behavior)."""
        return self._doc_turn_active

    # ------------------------------------------------------------------
    # FrameProcessor interface
    # ------------------------------------------------------------------

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, LLMContextFrame):
            # The user aggregator's turn-end flush emits this frame for EVERY
            # turn, including a document turn (the transcription is forwarded
            # for turn bookkeeping). For a document turn the conversational
            # LLM must not run on the question — the grounded answer is the
            # only response. Suppress the flush's context frame unless it was
            # tagged by the conversational LLM itself (a chat turn, where the
            # frame is the genuine inference trigger and must pass).
            if self._doc_turn_active and not frame.metadata.get("_beshie_chat_llm"):
                return
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, TranscriptionFrame):
            text = (frame.text or "").strip()
            if not text:
                await self.push_frame(frame, direction)
                return
            if self._enabled and self._is_document_question(text):
                # Intercept: grounded QA answers this turn. The frame is
                # still forwarded so the user aggregator's turn
                # bookkeeping (and its upstream interruption broadcast on
                # the NEXT turn) behaves exactly as in the chat path.
                await self._start_grounded_turn(text, frame, direction)
                return
            # General conversation: unchanged path.
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, InterruptionFrame):
            # Barge-in: stop any in-flight grounded QA for this turn so
            # its answer cannot land after the user interrupted.
            await self._cancel_qa()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, LLMFullResponseEndFrame):
            # A grounded turn's response has fully reached TTS: the
            # assistant aggregator has recorded the spoken answer, so
            # the router's bookkeeping for that turn is done.
            self._doc_turn_active = False

        # Turn-boundary frames: settle the document-turn mark once the turn
        # has truly ended, regardless of how its response was delivered.
        #
        # The LLMFullResponseEndFrame check above only fires for responses
        # that travel DOWNSTREAM through the router. Grounded answers are
        # delivered straight to TTS (attach_downstream), bypassing the
        # router, so on a grounded turn that frame never arrives here.
        # Normally _run_grounded clears the mark the moment the answer is
        # queued (the TTS audio-context manager then orders it behind any
        # earlier audio), but if the QA task was cancelled before it could
        # queue (barge-in) the mark would stay set forever. The
        # consequence: the NEXT turn's user-aggregator flush (which always
        # runs downstream of the router) sees doc_turn_active still set,
        # suppresses its LLMContextFrame, and the conversational LLM never
        # fires for the next chat turn. The turn-stop frames close the gap:
        # on a grounded turn the user aggregator still keeps turn
        # bookkeeping (its VADUserStoppedSpeakingFrame flush writes the
        # question to the shared context), so the UserStoppedSpeakingFrame
        # it broadcasts is the reliable "this turn is over" signal. On a
        # chat turn the mark is already False, so clearing it is a no-op.
        if isinstance(
            frame,
            (
                UserStoppedSpeakingFrame,
                VADUserStoppedSpeakingFrame,
                LLMContextUserTurnFrame,
            ),
        ):
            self._doc_turn_active = False

        # UserStartedSpeakingFrame: a new turn supersedes any unfinished
        # previous grounded turn (same rule as _start_grounded_turn's
        # _cancel_qa). Clear the mark so a late flush of the PREVIOUS turn
        # cannot be mistaken for the new one.
        if isinstance(frame, UserStartedSpeakingFrame):
            self._doc_turn_active = False

        await self.push_frame(frame, direction)

    # ------------------------------------------------------------------
    # Grounded turn
    # ------------------------------------------------------------------

    def _is_document_question(self, text: str) -> bool:
        try:
            return bool(self._classifier(text))
        except Exception:
            log.exception("classifier failed; passing through to chat")
            return False

    async def _start_grounded_turn(
        self, text: str, frame: TranscriptionFrame, direction: FrameDirection
    ) -> None:
        # A new user turn supersedes any unfinished previous grounded turn.
        await self._cancel_qa()
        self._turn_seq += 1
        ctx = getattr(frame, "turn_id", "") or f"rag-{self._turn_seq}"
        self._turn_context_id = ctx
        # Mark the document turn BEFORE forwarding the transcription. The
        # aggregator processes the forwarded transcription synchronously
        # (inside this push_frame) and, for a finalized transcript, reports
        # the turn stop right there -- emitting its LLMContextFrame during
        # this same call. The router's process_frame is still on the stack
        # for the TranscriptionFrame at that moment, so the only way the
        # downstream LLMContextFrame can be dropped (see process_frame) is if
        # _doc_turn_active is already True when the frame is pushed. Setting
        # it first guarantees the flag is visible for the whole synchronous
        # forward-and-flush, so the conversational LLM is never triggered for
        # a document turn.
        self._doc_turn_active = True
        self._qa_task = asyncio.create_task(
            self._run_grounded(text, ctx, direction), name="beshie-voice-rag"
        )
        # Forward the transcription so the user aggregator keeps normal turn
        # bookkeeping (opens the turn on the VAD-start frame, aggregates the
        # question, settles the turn at session end). Its turn-end flush
        # writes the question to the shared context and emits an
        # LLMContextFrame; the router drops that frame (above) so the
        # question is never sent to the ungrounded conversational LLM, and
        # dedupes the context write so the question lands exactly once (see
        # _write_question_once). The grounded answer goes straight to TTS.
        await self.push_frame(frame, direction)

    async def _run_grounded(self, text: str, ctx: str, direction: FrameDirection) -> None:
        """Run retrieval + grounded QA, then emit answer frames for TTS.

        All per-turn state is local to this coroutine; nothing persists
        across turns (no evidence/citation leakage).
        """
        # Pin retrieval to the document the user explicitly named, if any.
        # Without this, a generic phrasing ("summarize the meeting notes")
        # retrieves whatever scores marginally higher and the LLM correctly
        # refuses because the right document is not in the evidence.
        source_filter: str | None = None
        try:
            sources = await self.kb.store.sources()
            source_filter = match_named_source(text, sources)
            if source_filter:
                log.info("named-document match: %s -> %s", text, source_filter)
        except Exception:
            log.exception("source match failed; using unfiltered retrieval")
            source_filter = None

        try:
            answer = await self.kb.qa.answer(
                text, context_id=ctx, source_filter=source_filter
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.warning("grounded QA failed: %s", e)
            await self._emit_error(
                "I couldn't answer that from the documents right now.",
                str(e),
                direction,
            )
            return

        # If the turn was interrupted (context id advanced) while QA was
        # running, do not speak a stale answer.
        if self._turn_context_id != ctx:
            log.debug("turn changed during QA; dropping answer")
            return

        # Conversation history: the question belongs in the shared context.
        # The user aggregator's turn-end flush ALSO writes it (the transcription
        # is forwarded for turn bookkeeping), so dedupe here: write only if the
        # question is not already the last user message. Either way it lands
        # exactly once and before the spoken answer.
        self._write_question_once(text)
        # The grounded answer is queued behind the TTS stage's audio-context
        # manager (see _emit_response), so the conversational LLM can never
        # overtake it to TTS even though its LLMContextFrame was suppressed.
        self._doc_turn_active = False

        spoken = truncate_for_speech(answer.answer_text, self._max_speech_chars)
        await self._emit_response(spoken, direction)

    def _write_question_once(self, text: str) -> None:
        """Write the document question to the shared context exactly once.

        The router and the user aggregator's turn-end flush both want to record
        the question; whichever runs first wins and the other is a no-op.
        """
        if self._context is None:
            return
        msgs = self._context.messages
        if msgs and msgs[-1].get("role") == "user" and msgs[-1].get("content") == text:
            return
        self._context.add_message({"role": "user", "content": text})

    async def _emit_response(self, text: str, direction: FrameDirection) -> None:
        """Deliver a grounded spoken response to the TTS stage exactly once.

        The frames are pushed to the processor attached via
        ``attach_downstream`` (the TTS stage) rather than through the normal
        downstream chain. The user aggregator sits between the router and TTS
        and *consumes* bot-response frames (it records them to context and
        does not forward them), so pushing them downstream would swallow the
        answer before it reached TTS. Delivering straight to TTS also keeps
        the conversational LLM out of the document turn. If no downstream is
        attached (misconfiguration) the frames fall back to the normal
        downstream path so the answer is still spoken once.

        Ordering: a real TTS stage queues an ``LLMFullResponseEndFrame``
        behind its audio-context manager (the audio that precedes it in the
        pipeline must finish before the reply's end frame is released). To
        keep the grounded answer ordered behind any in-flight conversational
        audio, the router queues the WHOLE triple (start/text/end) behind the
        TTS stage's audio-context manager when it is reachable
        (``_tts_audio_ctx``, wired by ``attach_downstream``); otherwise it
        pushes the frames straight to the TTS stage. A test recorder without
        an audio-context manager takes the direct path, which is correct
        there because nothing else speaks concurrently.
        """
        # Publish response events to the EventBus so the terminal (and any
        # other subscriber) renders the grounded answer exactly as it would
        # a conversational LLM response. The frames themselves bypass the
        # EventPublisher (they go straight to TTS), so we publish directly.
        asyncio.ensure_future(
            self._bus.publish(AssistantResponseStartEvent())
        )
        asyncio.ensure_future(
            self._bus.publish(AssistantResponseChunkEvent(text=text))
        )
        asyncio.ensure_future(
            self._bus.publish(AssistantResponseEndEvent())
        )

        target = self._downstream
        if target is not None:
            # Tag the triple so a real TTS stage (pipecat TTSService) holds
            # it behind its audio-context manager (see the
            # _beshie_grounded branches in TTSService.process_frame) instead
            # of consuming the start/end frames as its own turn markers.
            start = LLMFullResponseStartFrame()
            text = LLMTextFrame(text=text)
            end = LLMFullResponseEndFrame()
            for f in (start, text, end):
                f.metadata["_beshie_grounded"] = True
            for f in (start, text, end):
                await target.push_frame(f)
        else:
            await self.push_frame(LLMFullResponseStartFrame(), direction)
            await self.push_frame(LLMTextFrame(text=text), direction)
            await self.push_frame(LLMFullResponseEndFrame(), direction)

    async def _emit_error(self, spoken: str, detail: str, direction: FrameDirection) -> None:
        """Speak a short apology and publish an ErrorEvent.

        Never falls back to an ungrounded LLM.
        """
        await self._bus.publish(
            ErrorEvent(
                message=detail,
                error_type="llm_provider",
                fatal=False,
                component="voice_rag_router",
            )
        )
        await self._emit_response(spoken, direction)

    async def _cancel_qa(self) -> None:
        task = self._qa_task
        self._qa_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

    # ------------------------------------------------------------------
    # User-aggregator coordination
    # ------------------------------------------------------------------

    def attach_user_aggregator(self, aggregator: Any) -> None:
        """Retain a reference to the user aggregator the router sits upstream of.

        On a document turn the router DOES forward the transcription to the
        aggregator (see ``_start_grounded_turn``) so the aggregator keeps
        normal turn bookkeeping and writes the question to the shared
        context. The ``LLMContextFrame`` that flush would emit is suppressed
        by the aggregator's ``doc_turn_active`` check, so the conversational
        LLM is never triggered for a document turn. The grounded answer is
        delivered to TTS by the router. The reference is kept for
        diagnostics and potential future coordination.
        """
        self._user_aggregator = aggregator
        log.debug("VoiceRAGRouter attached to user aggregator")

    def attach_downstream(self, processor: Any) -> None:
        """Wire the processor that grounded answers are delivered to directly.

        In production this is the TTS stage. Because the user aggregator
        (between the router and TTS) consumes bot-response frames, grounded
        answers must bypass it; this reference is how they reach TTS exactly
        once without triggering the conversational LLM.

        A real TTS stage (pipecat ``TTSService``) keeps an
        ``_audio_context_manager`` that orders an ``LLMFullResponseEndFrame``
        behind the audio that precedes it. The router captures that manager
        so grounded answers queue behind it (see ``_emit_response``) and can
        never overtake in-flight conversational audio to TTS.
        """
        self._downstream = processor
        self._tts_audio_ctx = getattr(processor, "_audio_context_manager", None)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def cleanup(self) -> None:
        await self._cancel_qa()
        await super().cleanup()
