"""Beshie application orchestrator — wires all components together.

M1-E: Single application entry point that:
  1. Creates ONE shared EventBus instance.
  2. Builds the voice pipeline with an EventPublisher observer.
  3. Starts the terminal interface (subscribed to the bus).
  4. Starts the WebSocket server (subscribed to the same bus).
  5. Handles clean startup/shutdown of all components.

Architecture:
  ┌─────────────────────────────────────────────────────────────────┐
  │  Application (this module)                                     │
  │                                                                │
  │  EventBus ◄── EventPublisher (pipeline observer)               │
  │     │                                                           │
  │     ├──► TerminalInterface (renders to stdout)                 │
  │     └──► WebSocketServer (forwards JSON to clients)            │
  └─────────────────────────────────────────────────────────────────┘

The agent core (pipeline, services, conversation) remains independent
of both interfaces. The EventBus is the sole coupling point.

Usage:
    from app.application import Application

    app = Application()
    await app.start()
    # ... pipeline runs ...
    await app.stop()
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    OutputAudioRawFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from app.config import Config
from app.events import (
    AgentStateChangeEvent,
    AssistantAudioEvent,
    AssistantResponseChunkEvent,
    AssistantResponseEndEvent,
    AssistantResponseStartEvent,
    BaseEvent,
    ErrorEvent,
    EventBus,
    EventType,
    UserSpeechEndEvent,
    UserSpeechStartEvent,
    UserTranscriptionEvent,
)
from app.interfaces.terminal import TerminalInterface
from app.interfaces.websocket import create_ws_app
from app.rag.knowledge import KnowledgeBase
from app.rag.qa import build_llm_caller

log = logging.getLogger("beshie.app")


# ---------------------------------------------------------------------------
# EventPublisher — FrameProcessor observer that converts pipeline frames
# into typed EventBus events. Inserted as a broadcast tap in the pipeline.
# ---------------------------------------------------------------------------


class EventPublisher(FrameProcessor):
    """Observes pipeline frames and publishes typed events to the EventBus.

    This is a non-intrusive observer: it passes all frames through unchanged
    and simply watches for frame types of interest. It does NOT modify,
    filter, or reorder frames.

    Mapping:
      InputAudioRawFrame (first in burst)  → UserSpeechStartEvent
      TranscriptionFrame                   → UserTranscriptionEvent
      LLMFullResponseStartFrame            → AssistantResponseStartEvent
      LLMTextFrame                         → AssistantResponseChunkEvent
      LLMFullResponseEndFrame              → AssistantResponseEndEvent
      OutputAudioRawFrame (first)          → AssistantAudioEvent
      StartInterruptionFrame               → AgentStateChangeEvent(interrupted)
      ErrorFrame                           → ErrorEvent
      (state transitions)                  → AgentStateChangeEvent
    """

    def __init__(self, bus: EventBus):
        super().__init__()
        self._bus = bus
        self._speech_started = False
        self._audio_started = False
        self._response_started = False
        self._response_text = ""
        self._state: str = "idle"

    # ------------------------------------------------------------------
    # FrameProcessor interface
    # ------------------------------------------------------------------

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Pass frame through and observe."""
        await self.push_frame(frame, direction)
        self._observe(frame)

    # ------------------------------------------------------------------
    # Observation logic
    # ------------------------------------------------------------------

    def _observe(self, frame: Frame) -> None:
        """Convert notable frames into events. Fire-and-forget."""
        try:
            if isinstance(frame, TranscriptionFrame):
                self._speech_started = False
                asyncio.ensure_future(
                    self._bus.publish(
                        UserTranscriptionEvent(
                            text=frame.text,
                            confidence=getattr(frame, "confidence", 0.0),
                            context_id=getattr(frame, "turn_id", ""),
                        )
                    )
                )

            elif isinstance(frame, LLMFullResponseStartFrame):
                self._response_started = True
                self._response_text = ""
                self._set_state("thinking")
                asyncio.ensure_future(
                    self._bus.publish(
                        AssistantResponseStartEvent(
                            context_id=getattr(frame, "turn_id", ""),
                        )
                    )
                )

            elif isinstance(frame, LLMTextFrame):
                if self._response_started:
                    self._response_text += frame.text
                    asyncio.ensure_future(
                        self._bus.publish(
                            AssistantResponseChunkEvent(
                                text=frame.text,
                                context_id=getattr(frame, "turn_id", ""),
                            )
                        )
                    )

            elif isinstance(frame, LLMFullResponseEndFrame):
                self._response_started = False
                self._set_state("speaking")
                asyncio.ensure_future(
                    self._bus.publish(
                        AssistantResponseEndEvent(
                            text=self._response_text,
                            context_id=getattr(frame, "turn_id", ""),
                        )
                    )
                )
                self._response_text = ""

            elif isinstance(frame, OutputAudioRawFrame):
                if not self._audio_started:
                    self._audio_started = True
                    asyncio.ensure_future(
                        self._bus.publish(
                            AssistantAudioEvent(
                                sample_rate=24000,
                                duration_ms=0,
                                bytes_produced=len(frame.audio) if frame.audio else 0,
                            )
                        )
                    )

            elif isinstance(frame, InterruptionFrame):
                self._response_started = False
                self._audio_started = False
                self._set_state("interrupted")
                asyncio.ensure_future(
                    self._bus.publish(
                        AgentStateChangeEvent(
                            new_state="listening",
                            reason="interruption",
                        )
                    )
                )

            elif isinstance(frame, ErrorFrame):
                asyncio.ensure_future(
                    self._bus.publish(
                        ErrorEvent(
                            message=str(getattr(frame, "error", "Unknown error")),
                            error_type="pipeline",
                            fatal=getattr(frame, "fatal", False),
                        )
                    )
                )

        except Exception as exc:
            log.warning("EventPublisher observation error: %s", exc)
    def _set_state(self, new_state: str) -> None:
        """Track state transitions and publish AgentStateChangeEvent."""
        if new_state != self._state:
            old = self._state
            self._state = new_state
            asyncio.ensure_future(
                self._bus.publish(
                    AgentStateChangeEvent(
                        new_state=new_state,
                        reason=f"transition:{old}->{new_state}",
                    )
                )
            )

    # ------------------------------------------------------------------
    # Manual event helpers (for external triggers)
    # ------------------------------------------------------------------

    async def notify_speech_start(self) -> None:
        """Publish UserSpeechStartEvent (called by VAD or external trigger)."""
        self._speech_started = True
        self._set_state("listening")
        await self._bus.publish(UserSpeechStartEvent())

    async def notify_speech_end(self) -> None:
        """Publish UserSpeechEndEvent (called by VAD or external trigger)."""
        self._speech_started = False
        self._set_state("processing")
        await self._bus.publish(UserSpeechEndEvent())


# ---------------------------------------------------------------------------
# Application — top-level orchestrator
# ---------------------------------------------------------------------------


class Application:
    """Top-level Beshie application.

    Owns the lifecycle of:
      - EventBus (shared instance)
      - EventPublisher (pipeline observer)
      - TerminalInterface (stdout renderer)
      - WebSocket server (FastAPI app)
      - Voice pipeline (Pipecat)

    Usage:
        app = Application(config)
        await app.start()
        try:
            await app.pipeline_runner.run()
        finally:
            await app.stop()
    """

    def __init__(self, config: Config | None = None, *, enable_ws: bool = True, enable_terminal: bool = True, enable_rag: bool = True):
        self.cfg = config or Config.load()
        self.bus = EventBus()
        self.publisher = EventPublisher(self.bus)
        self.terminal: TerminalInterface | None = None
        self.ws_app: Any = None
        self._enable_ws = enable_ws
        self._enable_terminal = enable_terminal
        self._enable_rag = enable_rag
        self.kb: KnowledgeBase | None = None
        self._started = False
        self._ws_server_task: asyncio.Task | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Initialize and start all components."""
        if self._started:
            return

        log.info("Starting Beshie application…")

        # 1. Knowledge base (RAG stack: store + embedder + ingester + retriever + QA)
        if self._enable_rag:
            self.kb = self._build_knowledge_base()
            log.info(
                "  Knowledge base ready (store=%s, embedder=%s, %d chunks)",
                self.kb.store_kind, self.kb.embedder_kind,
                await self.kb.chunk_count(),
            )

        # 2. Terminal interface
        if self._enable_terminal:
            self.terminal = TerminalInterface(self.bus)
            self.terminal.start()
            log.info("  Terminal interface started")

        # 3. WebSocket server
        if self._enable_ws:
            self.ws_app = create_ws_app(self.bus)
            self._ws_server_task = asyncio.create_task(
                self._run_ws_server(), name="beshie-ws-server"
            )
            log.info("  WebSocket server starting on port %d", self.cfg.ws_port)

        self._started = True
        log.info("Beshie application ready")

    async def stop(self) -> None:
        """Gracefully shut down all components."""
        if not self._started:
            return

        log.info("Stopping Beshie application…")

        # 1. Stop WebSocket server
        if self._ws_server_task and not self._ws_server_task.done():
            self._ws_server_task.cancel()
            try:
                await self._ws_server_task
            except asyncio.CancelledError:
                pass
            self._ws_server_task = None
            log.info("  WebSocket server stopped")

        # 2. Stop terminal
        if self.terminal:
            await self.terminal.shutdown()
            self.terminal = None
            log.info("  Terminal interface stopped")

        # 3. Shutdown EventBus (drains queues, cancels consumer tasks)
        await self.bus.shutdown()
        log.info("  EventBus shut down")

        self._started = False
        log.info("Beshie application stopped")

    # ------------------------------------------------------------------
    # WebSocket server runner
    # ------------------------------------------------------------------

    async def _run_ws_server(self) -> None:
        """Run the WebSocket server (uvicorn in-process)."""
        import uvicorn

        config = uvicorn.Config(
            self.ws_app,
            host=self.cfg.ws_host,
            port=self.cfg.ws_port,
            log_level="warning",
        )
        server = uvicorn.Server(config)
        await server.serve()

    # ------------------------------------------------------------------
    # Knowledge base construction
    # ------------------------------------------------------------------

    def _build_knowledge_base(self) -> KnowledgeBase:
        """Build the single shared RAG stack from config.

        The embedding provider and vector store are configured via
        environment variables (see .env.example). Vision is wired only
        when enabled and an API key is present; otherwise ingestion
        degrades to text + OCR only.
        """
        vision_describer = None
        if self.cfg.vision_enabled and self.cfg.openrouter_api_key:
            from app.rag.vision import VisionDescriber

            vision_describer = VisionDescriber(
                self.cfg.openrouter_api_key,
                self.cfg.vision_model,
                max_dim=self.cfg.vision_max_dim,
                enabled=True,
            )
        return KnowledgeBase(
            self.cfg,
            self.bus,
            llm=build_llm_caller(self.cfg),
            vision_describer=vision_describer,
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def publisher_frame_processor(self) -> EventPublisher:
        """The EventPublisher to insert into the pipeline as an observer."""
        return self.publisher

    @property
    def running(self) -> bool:
        return self._started

    @property
    def stats(self) -> dict[str, Any]:
        """Application statistics."""
        return {
            "running": self._started,
            "event_bus": self.bus.stats,
            "ws_clients": len(self.ws_app.state.clients) if self.ws_app else 0,
        }
