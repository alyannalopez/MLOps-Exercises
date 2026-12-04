"""Beshie EventBus — typed event definitions and async pub/sub.

M1-C: Provides a decoupled event bus that the voice pipeline, future
WebSocket interface, terminal dashboard, and any other consumer can use
without coupling to each other.

Design principles:
  * Independent of terminal and WebSocket interfaces.
  * Asynchronous publish/subscribe — never blocks the voice pipeline.
  * Typed events via dataclasses with a common base.
  * Ordering guarantee: events are delivered to each subscriber in the
    order they were published (single-consumer asyncio.Queue per handler).
  * Error isolation: a failing subscriber does not affect others.

Usage:
    bus = EventBus()

    @bus.on(EventType.USER_TRANSCRIPTION)
    async def handle_transcript(event: UserTranscriptionEvent):
        print(event.text)

    await bus.publish(UserTranscriptionEvent(text="hello"))

    # Later:
    bus.unsubscribe(sub_id)
    await bus.shutdown()
"""
from __future__ import annotations

import asyncio
import enum
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("beshie.events")


# ---------------------------------------------------------------------------
# Event types
# ---------------------------------------------------------------------------

class EventType(enum.Enum):
    """Enumeration of all event categories."""

    # User speech / transcription
    USER_SPEECH_START = "user.speech_start"
    USER_SPEECH_END = "user.speech_end"
    USER_TRANSCRIPTION = "user.transcription"

    # Assistant responses
    ASSISTANT_RESPONSE_START = "assistant.response_start"
    ASSISTANT_RESPONSE_CHUNK = "assistant.response_chunk"
    ASSISTANT_RESPONSE_END = "assistant.response_end"
    ASSISTANT_AUDIO = "assistant.audio"

    # Agent state changes
    AGENT_STATE_CHANGE = "agent.state_change"

    # Tool activity
    TOOL_CALL_START = "tool.call_start"
    TOOL_CALL_PROGRESS = "tool.call_progress"
    TOOL_CALL_END = "tool.call_end"

    # Errors
    ERROR = "error"

    # Citations
    CITATION = "citation"

    # Ingestion / research progress
    INGESTION_PROGRESS = "ingestion.progress"
    RESEARCH_PROGRESS = "research.progress"


# ---------------------------------------------------------------------------
# Typed event dataclasses
# ---------------------------------------------------------------------------

@dataclass
class BaseEvent:
    """Common fields for all events."""
    event_type: EventType = field(init=False)
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp: float = field(default_factory=time.time)
    source: str = ""          # component name that emitted the event
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Subclasses declare _event_type as a class-level default; pick it up.
        etype = getattr(type(self), "_event_type", None)
        if etype is not None and isinstance(etype, EventType):
            self.event_type = etype


# --- User speech / transcription ---

@dataclass
class UserSpeechStartEvent(BaseEvent):
    """Emitted when VAD detects the start of user speech."""
    _event_type: EventType = field(default=EventType.USER_SPEECH_START, init=False, repr=False)
    context_id: str = ""


@dataclass
class UserSpeechEndEvent(BaseEvent):
    """Emitted when VAD detects end of user speech (endpointing)."""
    _event_type: EventType = field(default=EventType.USER_SPEECH_END, init=False, repr=False)
    context_id: str = ""
    duration_ms: float = 0.0


@dataclass
class UserTranscriptionEvent(BaseEvent):
    """Emitted when STT produces a transcription for a user utterance."""
    _event_type: EventType = field(default=EventType.USER_TRANSCRIPTION, init=False, repr=False)
    text: str = ""
    context_id: str = ""
    confidence: float = 1.0
    audio_duration_ms: float = 0.0
    inference_ms: float = 0.0


# --- Assistant responses ---

@dataclass
class AssistantResponseStartEvent(BaseEvent):
    """Emitted when the LLM begins generating a response."""
    _event_type: EventType = field(default=EventType.ASSISTANT_RESPONSE_START, init=False, repr=False)
    context_id: str = ""


@dataclass
class AssistantResponseChunkEvent(BaseEvent):
    """Emitted for each incremental LLM text chunk (streaming)."""
    _event_type: EventType = field(default=EventType.ASSISTANT_RESPONSE_CHUNK, init=False, repr=False)
    text: str = ""
    context_id: str = ""


@dataclass
class AssistantResponseEndEvent(BaseEvent):
    """Emitted when the LLM finishes generating a response."""
    _event_type: EventType = field(default=EventType.ASSISTANT_RESPONSE_END, init=False, repr=False)
    text: str = ""
    context_id: str = ""
    total_tokens: int = 0
    latency_ms: float = 0.0


@dataclass
class AssistantAudioEvent(BaseEvent):
    """Emitted when TTS audio is ready for playback."""
    _event_type: EventType = field(default=EventType.ASSISTANT_AUDIO, init=False, repr=False)
    context_id: str = ""
    sample_rate: int = 24000
    duration_ms: float = 0.0
    bytes_produced: int = 0


# --- Agent state ---

@dataclass
class AgentStateChangeEvent(BaseEvent):
    """Emitted when the agent transitions between states."""
    _event_type: EventType = field(default=EventType.AGENT_STATE_CHANGE, init=False, repr=False)
    previous_state: str = ""
    new_state: str = ""
    reason: str = ""


# --- Tool activity ---

@dataclass
class ToolCallStartEvent(BaseEvent):
    """Emitted when the agent initiates a tool call."""
    _event_type: EventType = field(default=EventType.TOOL_CALL_START, init=False, repr=False)
    tool_name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    call_id: str = ""


@dataclass
class ToolCallProgressEvent(BaseEvent):
    """Emitted during long-running tool execution."""
    _event_type: EventType = field(default=EventType.TOOL_CALL_PROGRESS, init=False, repr=False)
    tool_name: str = ""
    call_id: str = ""
    progress: float = 0.0       # 0.0 – 1.0
    message: str = ""


@dataclass
class ToolCallEndEvent(BaseEvent):
    """Emitted when a tool call completes."""
    _event_type: EventType = field(default=EventType.TOOL_CALL_END, init=False, repr=False)
    tool_name: str = ""
    call_id: str = ""
    success: bool = True
    result_summary: str = ""
    duration_ms: float = 0.0


# --- Errors ---

@dataclass
class ErrorEvent(BaseEvent):
    """Emitted when a recoverable or fatal error occurs."""
    _event_type: EventType = field(default=EventType.ERROR, init=False, repr=False)
    message: str = ""
    error_type: str = ""        # e.g. "network", "model", "validation"
    fatal: bool = False
    component: str = ""


# --- Citations ---

@dataclass
class CitationEvent(BaseEvent):
    """Emitted when the agent produces a citation for a factual claim.

    Provenance fields (all optional; filled when the underlying chunk
    carries them):
      * source_name — original filename or URL
      * page        — 1-based page number ("" = unknown)
      * section     — nearest preceding heading
      * asset_id    — figure/table/equation identifier, e.g. "[Fig. 1 of p.2]"
      * chunk_id    — stable chunk identifier for traceability
    """
    _event_type: EventType = field(default=EventType.CITATION, init=False, repr=False)
    source_type: str = ""       # "document" | "web"
    source_name: str = ""       # filename or URL
    page: str = ""              # page number (documents)
    section: str = ""           # nearest preceding heading
    asset_id: str = ""          # figure/table/equation identifier
    chunk_id: str = ""          # stable chunk identifier
    quote: str = ""             # supporting excerpt
    confidence: float = 1.0


# --- Ingestion / research progress ---

@dataclass
class IngestionProgressEvent(BaseEvent):
    """Emitted during document ingestion/indexing."""
    _event_type: EventType = field(default=EventType.INGESTION_PROGRESS, init=False, repr=False)
    file_name: str = ""
    stage: str = ""             # "downloading", "extracting", "chunking", "embedding", "done"
    progress: float = 0.0
    message: str = ""


@dataclass
class ResearchProgressEvent(BaseEvent):
    """Emitted during web research / multi-source retrieval."""
    _event_type: EventType = field(default=EventType.RESEARCH_PROGRESS, init=False, repr=False)
    query: str = ""
    stage: str = ""             # "searching", "fetching", "analyzing", "synthesizing", "done"
    progress: float = 0.0
    sources_found: int = 0
    message: str = ""


# ---------------------------------------------------------------------------
# Subscriber type
# ---------------------------------------------------------------------------

EventHandler = Callable[[BaseEvent], Awaitable[None]]


# ---------------------------------------------------------------------------
# EventBus
# ---------------------------------------------------------------------------

class EventBus:
    """Asynchronous publish/subscribe event bus.

    - Multiple subscribers per event type.
    - Wildcard subscribers (event_type=None) receive ALL events.
    - Per-subscriber asyncio.Queue ensures ordering and decoupling.
    - A failing subscriber is isolated (logged, not propagated).
    - Non-blocking publish: enqueues to queues, does not await handlers.
    - shutdown() drains and stops all consumer tasks.
    """

    def __init__(self, *, queue_size: int = 256):
        self._queue_size = queue_size
        # event_type -> list of (handler, queue, task)
        self._subscribers: dict[EventType, list[tuple[EventHandler, asyncio.Queue, asyncio.Task]]] = {}
        # wildcard subscribers (receive all events)
        self._wildcard_subscribers: list[tuple[EventHandler, asyncio.Queue, asyncio.Task]] = []
        # map id(queue) -> subscription_id for O(1) unsubscription
        self._queue_to_sub: dict[int, str] = {}
        self._shutdown_event = asyncio.Event()
        self._total_published = 0
        self._total_delivered = 0
        self._total_errors = 0

    # ------------------------------------------------------------------
    # Subscription
    # ------------------------------------------------------------------

    def subscribe(self, handler: EventHandler, event_type: EventType | None = None) -> str:
        """Register a handler. Returns a subscription ID for later unsubscription.

        Args:
            handler: Async callable receiving a BaseEvent.
            event_type: Specific event type, or None for wildcard (all events).

        Returns:
            Subscription ID (12-char hex string).
        """
        sub_id = uuid.uuid4().hex[:12]
        queue: asyncio.Queue[BaseEvent | None] = asyncio.Queue(maxsize=self._queue_size)
        self._queue_to_sub[id(queue)] = sub_id
        task = asyncio.create_task(
            self._consumer_loop(handler, queue, sub_id),
            name=f"eventbus-{sub_id}",
        )

        if event_type is None:
            self._wildcard_subscribers.append((handler, queue, task))
        else:
            self._subscribers.setdefault(event_type, []).append((handler, queue, task))

        log.debug("Subscribed %s to %s", sub_id, event_type.value if event_type else "*")
        return sub_id

    def unsubscribe(self, sub_id: str) -> bool:
        """Remove a subscriber by ID. Returns True if found and removed."""
        # Check typed subscriptions
        for etype in list(self._subscribers.keys()):
            subs = self._subscribers[etype]
            for i, (handler, queue, task) in enumerate(subs):
                if self._queue_to_sub.get(id(queue)) == sub_id:
                    subs.pop(i)
                    del self._queue_to_sub[id(queue)]
                    task.cancel()
                    try:
                        queue.put_nowait(None)
                    except asyncio.QueueFull:
                        pass
                    log.debug("Unsubscribed %s from %s", sub_id, etype.value)
                    return True

        # Check wildcard
        for i, (handler, queue, task) in enumerate(self._wildcard_subscribers):
            if self._queue_to_sub.get(id(queue)) == sub_id:
                self._wildcard_subscribers.pop(i)
                del self._queue_to_sub[id(queue)]
                task.cancel()
                try:
                    queue.put_nowait(None)
                except asyncio.QueueFull:
                    pass
                log.debug("Unsubscribed wildcard %s", sub_id)
                return True

        return False

    # ------------------------------------------------------------------
    # Decorator sugar
    # ------------------------------------------------------------------

    def on(self, event_type: EventType | None = None):
        """Decorator for subscribing a handler.

        Usage:
            @bus.on(EventType.USER_TRANSCRIPTION)
            async def handle(event: BaseEvent): ...
        """
        def decorator(handler: EventHandler) -> EventHandler:
            self.subscribe(handler, event_type)
            return handler
        return decorator

    # ------------------------------------------------------------------
    # Publishing
    # ------------------------------------------------------------------

    async def publish(self, event: BaseEvent) -> int:
        """Publish an event to all matching subscribers.

        Non-blocking: enqueues to subscriber queues and returns immediately.
        Returns the number of subscribers that received the event.
        """
        if self._shutdown_event.is_set():
            log.warning("publish() called after shutdown; event dropped")
            return 0

        self._total_published += 1
        delivered = 0

        # Typed subscribers
        subs = self._subscribers.get(event.event_type, [])
        for handler, queue, task in subs:
            if not task.done():
                try:
                    queue.put_nowait(event)
                    delivered += 1
                except asyncio.QueueFull:
                    log.warning(
                        "Subscriber queue full (%s); event dropped",
                        event.event_type.value,
                    )

        # Wildcard subscribers
        for handler, queue, task in self._wildcard_subscribers:
            if not task.done():
                try:
                    queue.put_nowait(event)
                    delivered += 1
                except asyncio.QueueFull:
                    log.warning("Wildcard subscriber queue full; event dropped")

        return delivered

    # ------------------------------------------------------------------
    # Consumer loop (internal)
    # ------------------------------------------------------------------

    async def _consumer_loop(
        self,
        handler: EventHandler,
        queue: asyncio.Queue,
        sub_id: str,
    ) -> None:
        """Consume events from queue and invoke handler. Isolated per subscriber."""
        try:
            while True:
                event = await queue.get()
                if event is None:  # sentinel
                    break
                try:
                    await handler(event)
                    self._total_delivered += 1
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    self._total_errors += 1
                    log.error(
                        "Subscriber %s handler raised for %s: %s",
                        sub_id, event.event_type.value, e,
                        exc_info=True,
                    )
        except asyncio.CancelledError:
            log.debug("Consumer loop %s cancelled", sub_id)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def shutdown(self, timeout: float = 5.0) -> None:
        """Gracefully stop all consumer tasks.

        Sends sentinel to each queue, waits for tasks to finish.
        """
        self._shutdown_event.set()
        tasks: list[asyncio.Task] = []

        for etype, subs in self._subscribers.items():
            for handler, queue, task in subs:
                tasks.append(task)
                try:
                    queue.put_nowait(None)
                except asyncio.QueueFull:
                    task.cancel()

        for handler, queue, task in self._wildcard_subscribers:
            tasks.append(task)
            try:
                queue.put_nowait(None)
            except asyncio.QueueFull:
                task.cancel()

        if tasks:
            _, pending = await asyncio.wait(tasks, timeout=timeout)
            for t in pending:
                t.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

        self._subscribers.clear()
        self._wildcard_subscribers.clear()
        self._queue_to_sub.clear()
        log.info(
            "EventBus shut down. published=%d delivered=%d errors=%d",
            self._total_published, self._total_delivered, self._total_errors,
        )

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def subscriber_count(self) -> int:
        """Total number of active subscribers (typed + wildcard)."""
        count = sum(len(subs) for subs in self._subscribers.values())
        count += len(self._wildcard_subscribers)
        return count

    @property
    def stats(self) -> dict[str, int]:
        """Return delivery statistics."""
        return {
            "published": self._total_published,
            "delivered": self._total_delivered,
            "errors": self._total_errors,
            "subscribers": self.subscriber_count,
        }
