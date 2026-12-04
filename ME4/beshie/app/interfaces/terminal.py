"""Beshie terminal interface — renders EventBus events to stdout.

M1-D: A clean, readable terminal dashboard that subscribes to the EventBus
and displays user/assistant messages, agent states, tool activity, errors,
citations, and research progress.

Design:
  * Subscribes to the EventBus (wildcard) — zero coupling to the pipeline.
  * Non-blocking: the render handler is async and fast (print only).
  * Clean shutdown on Ctrl+C.
  * Usable independently of the WebSocket server.

Usage:
    from app.interfaces.terminal import TerminalInterface
    from app.events import EventBus

    bus = EventBus()
    term = TerminalInterface(bus)
    term.start()

    # ... run pipeline, publish events ...

    term.stop()
"""
from __future__ import annotations

import asyncio
import logging
import signal
import sys
import os
import time
from typing import Any

from app.events import (
    AgentStateChangeEvent,
    AssistantAudioEvent,
    AssistantResponseChunkEvent,
    AssistantResponseEndEvent,
    AssistantResponseStartEvent,
    BaseEvent,
    CitationEvent,
    ErrorEvent,
    EventBus,
    EventType,
    IngestionProgressEvent,
    ResearchProgressEvent,
    ToolCallEndEvent,
    ToolCallProgressEvent,
    ToolCallStartEvent,
    UserSpeechEndEvent,
    UserSpeechStartEvent,
    UserTranscriptionEvent,
)
from app.rag.knowledge import KnowledgeBase

log = logging.getLogger("beshie.terminal")

# ANSI colors (disabled if not a TTY)
_USE_COLOR = sys.stdout.isatty()


def _c(code: str, text: str) -> str:
    if not _USE_COLOR:
        return text
    return f"\033[{code}m{text}\033[0m"


def _bold(t: str) -> str:
    return _c("1", t)


def _dim(t: str) -> str:
    return _c("2", t)


def _cyan(t: str) -> str:
    return _c("36", t)


def _green(t: str) -> str:
    return _c("32", t)


def _yellow(t: str) -> str:
    return _c("33", t)


def _red(t: str) -> str:
    return _c("31", t)


def _magenta(t: str) -> str:
    return _c("35", t)


def _blue(t: str) -> str:
    return _c("34", t)


def _timestamp(ts: float) -> str:
    """Format a unix timestamp as HH:MM:SS."""
    t = time.localtime(ts)
    return f"{t.tm_hour:02d}:{t.tm_min:02d}:{t.tm_sec:02d}"


def _safe_print(*args, **kwargs) -> None:
    """print() that never crashes on a non-UTF-8 stdout.

    Some terminals / redirected streams expose a non-UTF-8 encoding, which
    raises UnicodeEncodeError on emoji (surrogate pairs). Fall back to a
    lossless ASCII rendering instead of aborting the session.
    """
    try:
        print(*args, **kwargs)
    except UnicodeEncodeError:
        enc = (getattr(sys.stdout, "encoding", None) or "ascii")
        safe = []
        for a in args:
            s = str(a)
            try:
                s.encode(enc)
            except (UnicodeEncodeError, LookupError):
                s = s.encode("ascii", "replace").decode("ascii")
            safe.append(s)
        print(*safe, **kwargs)


class TerminalInterface:
    """Renders EventBus events to the terminal.

    Subscribes as a wildcard handler — receives all events and dispatches
    to type-specific render methods.

    Thread-safety: all rendering happens on the event loop (async handler),
    so no locking is needed.
    """

    def __init__(self, bus: EventBus, *, verbose: bool = False):
        self._bus = bus
        self._verbose = verbose
        self._sub_id: str | None = None
        self._running = False
        # Track streaming state for assistant response chunks
        self._streaming = False
        self._stream_buffer: list[str] = []

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Subscribe to the EventBus and begin rendering."""
        if self._running:
            return
        self._sub_id = self._bus.subscribe(self._on_event, None)  # wildcard
        self._running = True
        self._render_banner()
        log.debug("Terminal interface started (sub=%s)", self._sub_id)

    def stop(self) -> None:
        """Unsubscribe and stop rendering."""
        if not self._running:
            return
        if self._sub_id:
            self._bus.unsubscribe(self._sub_id)
            self._sub_id = None
        self._running = False
        _safe_print(_dim("\n[terminal stopped]"))
        log.debug("Terminal interface stopped")

    async def shutdown(self) -> None:
        """Async shutdown (for use in async contexts)."""
        self.stop()

    # ------------------------------------------------------------------
    # RAG command interface (M1-H)
    # ------------------------------------------------------------------

    async def run_rag_session(self, kb: KnowledgeBase) -> None:
        """Interactive document Q&A loop.

        Reads commands from stdin:
          ingest <path>   — ingest a file or directory
          ask <question>  — grounded question (or 'ask' alone, then type)
          sources         — list ingested documents
          stats           — store/embedder/chunk info
          help            — show commands
          quit / exit     — leave the session

        Answers and citations are ALSO published to the EventBus, so any
        subscribed WebSocket client sees the same events.
        """
        _safe_print(_bold(_cyan("\n[Beshie document Q&A]")))
        _safe_print(_dim("Type 'help' for commands, 'quit' to exit.\n"))
        loop = asyncio.get_running_loop()
        while True:
            try:
                line = await loop.run_in_executor(None, lambda: input(_bold("beshie> ")))
            except (EOFError, KeyboardInterrupt):
                _safe_print()
                break
            line = line.strip()
            if not line:
                continue
            if line.lower() in ("quit", "exit", "q"):
                break
            if line.lower() == "help":
                self._print_help()
                continue
            if line.lower() == "sources":
                await self._rag_sources(kb)
                continue
            if line.lower() == "stats":
                await self._rag_stats(kb)
                continue
            if line.lower().startswith("ingest"):
                target = line[len("ingest"):].strip()
                if not target:
                    _safe_print(_red("  usage: ingest <file-or-directory>"))
                    continue
                await self._rag_ingest(kb, target)
                continue
            if line.lower().startswith("ask"):
                question = line[len("ask"):].strip()
                if not question:
                    question = (await loop.run_in_executor(None, lambda: input(_bold("question> ")))).strip()
                if not question:
                    continue
                await self._rag_ask(kb, question)
                continue
            # Bare text is treated as a question (convenience)
            await self._rag_ask(kb, line)

    def _print_help(self) -> None:
        _safe_print(_dim(
            "  ingest <path>   Ingest a document file or a directory of documents\n"
            "  ask <question>  Ask a grounded question about the ingested documents\n"
            "  sources         List ingested documents\n"
            "  stats           Show store, embedding provider, and chunk count\n"
            "  quit            Exit the Q&A session\n"
            "  (any other text is treated as a question)"
        ))

    async def _rag_ingest(self, kb: KnowledgeBase, target: str) -> None:
        _safe_print(_dim(f"  Ingesting {target} ..."))
        summary = await kb.ingest_path(target)
        _safe_print(_green(f"  Ingested {summary.succeeded}/{summary.total_files} file(s), "
                     f"{summary.total_chunks} chunk(s) added."))
        for err in summary.errors:
            _safe_print(_red(f"  ! {err}"))

    async def _rag_ask(self, kb: KnowledgeBase, question: str) -> None:
        _safe_print(_yellow(f"\n\u2753 {question}"))
        answer = await kb.qa.answer(question)
        if answer.abstained:
            _safe_print(_yellow(f"  \u26a0 {answer.answer_text}"))
        else:
            _safe_print(_green(f"\n\ud83e\udd16 Beshie: {answer.answer_text}"))
            if answer.conflict:
                _safe_print(_yellow("  (Note: retrieved sources disagree on this.)"))
            if answer.citations:
                _safe_print(_magenta("  Sources:"))
                for i, c in enumerate(answer.citations, 1):
                    _safe_print(_magenta(f"    [{i}] {c.render()}"))

    async def _rag_sources(self, kb: KnowledgeBase) -> None:
        sources = await kb.sources()
        if not sources:
            _safe_print(_dim("  (no documents ingested yet)"))
            return
        _safe_print(_dim(f"  {len(sources)} document(s) in the knowledge base:"))
        for s in sources:
            _safe_print(_dim(f"    \u2022 {s}"))

    async def _rag_stats(self, kb: KnowledgeBase) -> None:
        count = await kb.chunk_count()
        _safe_print(_dim(f"  store:        {kb.store_kind}"))
        _safe_print(_dim(f"  embedder:     {kb.embedder_kind} (fingerprint {kb.embedding_fingerprint})"))
        _safe_print(_dim(f"  chunks:       {count}"))
        _safe_print(_dim(f"  documents:    {len(await kb.sources())}"))

    # ------------------------------------------------------------------
    # Signal handling helper
    # ------------------------------------------------------------------

    def install_signal_handlers(self, loop: asyncio.AbstractEventLoop) -> None:
        """Install SIGINT/SIGTERM handlers for clean shutdown."""
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self._handle_shutdown_signal, sig)
            except (NotImplementedError, RuntimeError):
                # Windows or non-main-thread
                pass

    def _handle_shutdown_signal(self, sig: signal.Signals) -> None:
        log.info("Received signal %s — shutting down terminal", sig.name)
        self.stop()

    # ------------------------------------------------------------------
    # Event dispatch
    # ------------------------------------------------------------------

    async def _on_event(self, event: BaseEvent) -> None:
        """Wildcard handler — dispatch to type-specific renderer."""
        if not self._running:
            return
        try:
            self._dispatch(event)
        except Exception:
            log.exception("Terminal render error for %s", event.event_type.value)

    def _dispatch(self, event: BaseEvent) -> None:
        """Display only user transcriptions and assistant responses."""
    
        if isinstance(event, UserTranscriptionEvent):
            self._render_user_transcription(event)
    
        elif isinstance(event, AssistantResponseStartEvent):
            self._render_assistant_start(event)
    
        elif isinstance(event, AssistantResponseChunkEvent):
            self._render_assistant_chunk(event)
    
        elif isinstance(event, AssistantResponseEndEvent):
            self._render_assistant_end(event)
    
        # All other events are intentionally ignored.
    
    # ------------------------------------------------------------------
    # Render methods
    # ------------------------------------------------------------------

    def _get_audio_device(self, kind: str) -> str:
        """Return the name of the currently selected audio device."""
    
        try:
            import sounddevice as sd
    
            devices = sd.query_devices()
            default_input, default_output = sd.default.device
    
            index = default_input if kind == "input" else default_output
    
            if index is None or index < 0:
                return "Not detected"
    
            device = devices[int(index)]
    
            channels = (
                device["max_input_channels"]
                if kind == "input"
                else device["max_output_channels"]
            )
    
            if channels <= 0:
                return "Not detected"
    
            return str(device["name"])
    
        except Exception:
            return "Not detected"
    
    
    def _render_banner(self) -> None:
        llm = os.getenv("BESHIE_LLM_MODEL", "openai/gpt-4o-mini")
        stt = os.getenv(
            "BESHIE_STT_MODEL",
            "Whisper (Mac model server)"
        )
        tts = os.getenv(
            "BESHIE_TTS_MODEL",
            "Kokoro (Mac model server)"
        )
        voice = os.getenv("BESHIE_TTS_VOICE", "af_bella")
        vad = os.getenv("BESHIE_VAD", "Silero")
    
        microphone = self._get_audio_device("input")
        speaker = self._get_audio_device("output")
    
        _safe_print()
    
        _safe_print(_bold(_cyan(
            "╔══════════════════════════════════════════════════╗"
        )))
        _safe_print(_bold(_cyan(
            "║                    B E S H I E                   ║"
        )))
        _safe_print(_bold(_cyan(
            "║                Voice AI Assistant                 ║"
        )))
        _safe_print(_bold(_cyan(
            "╚══════════════════════════════════════════════════╝"
        )))
    
        _safe_print(_bold("  MODELS"))
        _safe_print(f"  LLM        {llm}")
        _safe_print(f"  STT        {stt}")
        _safe_print(f"  TTS        {tts} ({voice})")
        _safe_print(f"  VAD        {vad}")
    
        _safe_print()
        _safe_print(_bold("  AUDIO DEVICES"))
        _safe_print(f"  Microphone {microphone}")
        _safe_print(f"  Speaker    {speaker}")
    
        _safe_print()
        _safe_print(_green("  Ready for conversation."))
        _safe_print(_dim("  Press Ctrl+C to stop."))
        _safe_print()
        
    def _render_user_transcription(
        self,
        event: UserTranscriptionEvent
    ) -> None:
        text = (event.text or "").strip()
    
        if text:
            _safe_print()
            _safe_print(
                _yellow("You: ") + text,
                flush=True
            )
    
    
    def _render_assistant_start(
        self,
        event: AssistantResponseStartEvent
    ) -> None:
        self._streaming = True
        self._stream_buffer = []
    
        _safe_print(
            _green("Beshie: "),
            end="",
            flush=True
        )
    
    
    def _render_assistant_chunk(
        self,
        event: AssistantResponseChunkEvent
    ) -> None:
        if not self._streaming:
            return
    
        self._stream_buffer.append(event.text)
        _safe_print(
            event.text,
            end="",
            flush=True
        )
    
    
    def _render_assistant_end(
        self,
        event: AssistantResponseEndEvent
    ) -> None:
        if self._streaming:
            # The response was already displayed through streaming chunks.
            # Do not print it again.
            self._streaming = False
            self._stream_buffer = []
            _safe_print()
    
        elif event.text:
            # Fallback when no streaming start/chunk events were received.
            _safe_print(
                _green("Beshie: ") + event.text
            )

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._running

    @property
    def subscription_id(self) -> str | None:
        return self._sub_id
