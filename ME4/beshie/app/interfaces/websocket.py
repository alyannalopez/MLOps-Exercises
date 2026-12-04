"""Beshie WebSocket interface — exposes EventBus events to web clients.

M1-D: FastAPI WebSocket server that subscribes to the EventBus on client
connect and forwards events as structured JSON messages.

Message envelope (outbound):
    {
        "event_id":   "a1b2c3d4e5f6",
        "event_type": "user.transcription",
        "timestamp":  1795959543.606,
        "source":     "pipeline",
        "payload":    { ... event-specific fields ... },
        "metadata":   { ... optional extra context ... }
    }

Client commands (inbound, JSON):
    {"cmd": "ping"}        → {"cmd": "pong", "timestamp": ...}
    {"cmd": "subscribe", "types": ["user.transcription", ...]}
                            → {"cmd": "subscribed", "types": [...]}
    {"cmd": "unsubscribe", "types": [...]}
                            → {"cmd": "unsubscribed", "types": [...]}
    {"cmd": "filter", "types": [...]}   (alias for subscribe)
    Unknown cmd            → {"cmd": "error", "error": "unknown_command"}

Backpressure:
    Each client has a bounded outbound queue (default 128 events).
    When full, the oldest event is dropped and a "queue_overflow" notice
    is sent once per burst. The voice pipeline is NEVER blocked.

Security:
    No API keys, environment variables, or internal secrets are ever
    included in events or error messages.

Usage:
    from app.interfaces.websocket import create_ws_app
    from app.events import EventBus

    bus = EventBus()
    app = create_ws_app(bus)

    # Run with uvicorn:
    # uvicorn app.interfaces.websocket:app --host 0.0.0.0 --port 8302
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import asdict, fields
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.websockets import WebSocketState

from app.events import BaseEvent, EventBus, EventType

log = logging.getLogger("beshie.websocket")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_QUEUE_SIZE = 128  # bounded outbound queue per client
OVERFLOW_NOTICE_COOLDOWN = 5.0  # seconds between overflow notices per client

# Event fields that are part of the envelope (not the payload)
_ENVELOPE_FIELDS = frozenset({
    "event_id", "event_type", "timestamp", "source", "metadata",
})

# Fields that must NEVER be serialized (defense in depth)
_FORBIDDEN_KEYS = frozenset({
    "api_key", "apikey", "secret", "token", "password", "credential",
    "openrouter_api_key", "github_token", "authorization",
})


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

def serialize_event(event: BaseEvent) -> dict[str, Any]:
    """Convert a BaseEvent dataclass to a JSON-safe envelope dict.

    The envelope contains: event_id, event_type, timestamp, source, metadata
    The payload contains all other fields (minus internal ones).
    """
    raw = asdict(event)

    # Remove internal/non-serializable fields
    raw.pop("_event_type", None)

    # Build envelope — convert EventType enum to its string value
    envelope: dict[str, Any] = {
        "event_id": raw.pop("event_id", ""),
        "event_type": raw.pop("event_type", None),
        "timestamp": raw.pop("timestamp", 0.0),
        "source": raw.pop("source", ""),
        "metadata": raw.pop("metadata", {}),
    }
    # Ensure event_type is a string, not an enum
    if isinstance(envelope["event_type"], EventType):
        envelope["event_type"] = envelope["event_type"].value
    elif envelope["event_type"] is None:
        envelope["event_type"] = event.event_type.value

    # Sanitize: remove forbidden keys recursively (payload AND metadata)
    raw = _sanitize(raw)
    envelope["metadata"] = _sanitize(envelope["metadata"])

    envelope["payload"] = raw
    return envelope


def _sanitize(obj: Any) -> Any:
    """Recursively remove forbidden keys from dicts/lists."""
    if isinstance(obj, dict):
        return {
            k: _sanitize(v)
            for k, v in obj.items()
            if k.lower() not in _FORBIDDEN_KEYS and not k.startswith("_")
        }
    if isinstance(obj, (list, tuple)):
        return [_sanitize(item) for item in obj]
    return obj


def event_to_json(event: BaseEvent) -> str:
    """Serialize event to a JSON string for WebSocket send."""
    return json.dumps(serialize_event(event), default=str)


# ---------------------------------------------------------------------------
# Client session
# ---------------------------------------------------------------------------

class WsClientSession:
    """Tracks a single WebSocket client's subscription state."""

    __slots__ = (
        "ws", "sub_id", "out_queue", "task",
        "active_types", "overflow_last_sent",
    )

    def __init__(self, ws: WebSocket, bus: EventBus, queue_size: int = MAX_QUEUE_SIZE):
        self.ws = ws
        self.sub_id: str | None = None
        self.out_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=queue_size)
        self.task: asyncio.Task | None = None
        # None = all events; set = filtered
        self.active_types: set[EventType] | None = None
        self.overflow_last_sent: float = 0.0

    def is_active(self, event: BaseEvent) -> bool:
        """Check if this client should receive the given event."""
        if self.active_types is None:
            return True
        return event.event_type in self.active_types

    async def start_sender(self) -> None:
        """Start the outbound sender task (drains queue → WebSocket)."""
        self.task = asyncio.create_task(
            self._sender_loop(), name=f"ws-sender-{id(self.ws)}"
        )

    async def _sender_loop(self) -> None:
        """Drain the outbound queue and send JSON to the WebSocket."""
        try:
            while True:
                msg = await self.out_queue.get()
                try:
                    await self.ws.send_text(json.dumps(msg, default=str))
                except Exception:
                    break
        except asyncio.CancelledError:
            pass
        except Exception:
            log.debug("Sender loop ended unexpectedly")

    async def enqueue(self, event: BaseEvent) -> None:
        """Enqueue a serialized event. Drops oldest on overflow."""
        envelope = serialize_event(event)
        try:
            self.out_queue.put_nowait(envelope)
        except asyncio.QueueFull:
            # Drop oldest, insert new
            try:
                self.out_queue.get_nowait()
                self.out_queue.put_nowait(envelope)
            except (asyncio.QueueEmpty, asyncio.QueueFull):
                pass
            # Send overflow notice (rate-limited)
            now = time.monotonic()
            if now - self.overflow_last_sent > OVERFLOW_NOTICE_COOLDOWN:
                self.overflow_last_sent = now
                notice = {
                    "event_id": "",
                    "event_type": "_system.queue_overflow",
                    "timestamp": time.time(),
                    "source": "websocket",
                    "payload": {"dropped": True, "queue_size": MAX_QUEUE_SIZE},
                    "metadata": {},
                }
                try:
                    self.out_queue.put_nowait(notice)
                except asyncio.QueueFull:
                    pass

    def cleanup(self) -> None:
        """Cancel sender task and unsubscribe from bus."""
        if self.task and not self.task.done():
            self.task.cancel()
        if self.sub_id:
            # Bus unsubscribe is sync
            pass  # handled by caller


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_ws_app(bus: EventBus) -> FastAPI:
    """Create a FastAPI app with the /ws WebSocket endpoint.

    Args:
        bus: The shared EventBus instance.

    Returns:
        Configured FastAPI application.
    """
    app = FastAPI(title="Beshie WebSocket", version="0.1.0")
    app.state.bus = bus
    app.state.clients: dict[int, WsClientSession] = {}  # id(ws) → session

    # --- Health (HTTP, for monitoring) ---
    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "clients": len(app.state.clients),
            "bus_subscribers": bus.stats.get("active_subscribers", 0),
        }

    # --- WebSocket endpoint ---
    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket):
        await ws.accept()
        session = WsClientSession(ws, bus)
        app.state.clients[id(ws)] = session

        # Subscribe to bus (wildcard — filtering done in handler)
        session.sub_id = bus.subscribe(lambda ev: _bus_handler(session, ev), None)
        await session.start_sender()

        # Send welcome message so clients know the connection is established
        await _safe_send(ws, {
            "cmd": "welcome",
            "timestamp": time.time(),
            "server": "beshie",
            "version": "0.1.0",
        })

        log.info("WS client connected (id=%s, total=%d)", id(ws), len(app.state.clients))

        try:
            # Receive loop: handle client commands
            while True:
                raw = await ws.receive_text()
                await _handle_client_message(ws, session, raw)
        except WebSocketDisconnect:
            log.info("WS client disconnected (id=%s)", id(ws))
        except Exception as e:
            log.warning("WS client error (id=%s): %s", id(ws), e)
        finally:
            # Cleanup
            if session.sub_id:
                bus.unsubscribe(session.sub_id)
            session.cleanup()
            app.state.clients.pop(id(ws), None)
            log.info("WS client cleaned up (id=%s, total=%d)", id(ws), len(app.state.clients))

    # --- Bus handler (called by EventBus consumer loop) ---
    async def _bus_handler(session: WsClientSession, event: BaseEvent) -> None:
        """Per-client bus handler: filter + enqueue."""
        if session.is_active(event):
            await session.enqueue(event)

    # --- Client message handler ---
    async def _handle_client_message(
        ws: WebSocket, session: WsClientSession, raw: str
    ) -> None:
        """Parse and handle inbound client commands."""
        try:
            msg = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            await _safe_send(ws, {"cmd": "error", "error": "invalid_json"})
            return

        if not isinstance(msg, dict):
            await _safe_send(ws, {"cmd": "error", "error": "expected_object"})
            return

        cmd = msg.get("cmd", "")

        if cmd == "ping":
            await _safe_send(ws, {"cmd": "pong", "timestamp": time.time()})

        elif cmd in ("subscribe", "filter"):
            types_raw = msg.get("types", [])
            if not types_raw:
                # Subscribe to all
                session.active_types = None
                await _safe_send(ws, {"cmd": "subscribed", "types": "all"})
            else:
                try:
                    session.active_types = {EventType(t) for t in types_raw}
                    await _safe_send(ws, {"cmd": "subscribed", "types": types_raw})
                except ValueError as e:
                    await _safe_send(ws, {"cmd": "error", "error": f"invalid_event_type: {e}"})

        elif cmd == "unsubscribe":
            types_raw = msg.get("types", [])
            if not types_raw:
                # Unsubscribe from all (effectively mute)
                session.active_types = set()  # empty set = receive nothing
                await _safe_send(ws, {"cmd": "unsubscribed", "types": "all"})
            else:
                try:
                    to_remove = {EventType(t) for t in types_raw}
                    if session.active_types is None:
                        # Was receiving all → switch to explicit set minus removals
                        all_types = set(EventType)
                        session.active_types = all_types - to_remove
                    else:
                        session.active_types -= to_remove
                    await _safe_send(ws, {"cmd": "unsubscribed", "types": types_raw})
                except ValueError as e:
                    await _safe_send(ws, {"cmd": "error", "error": f"invalid_event_type: {e}"})

        elif cmd == "status":
            await _safe_send(ws, {
                "cmd": "status",
                "subscribed": "all" if session.active_types is None
                              else sorted(t.value for t in session.active_types),
                "queue_depth": session.out_queue.qsize(),
            })

        else:
            await _safe_send(ws, {"cmd": "error", "error": "unknown_command", "received": cmd})

    # --- Safe send helper ---
    async def _safe_send(ws: WebSocket, data: dict) -> None:
        """Send JSON without raising if socket is closed."""
        try:
            if ws.client_state == WebSocketState.CONNECTED:
                await ws.send_text(json.dumps(data, default=str))
        except Exception:
            pass

    # --- Shutdown hook ---
    @app.on_event("shutdown")
    async def shutdown():
        """Clean up all client sessions on server shutdown."""
        for session in list(app.state.clients.values()):
            if session.sub_id:
                bus.unsubscribe(session.sub_id)
            session.cleanup()
        app.state.clients.clear()
        log.info("WebSocket server shut down cleanly")

    return app


# ---------------------------------------------------------------------------
# Module-level app (for uvicorn: app.interfaces.websocket:app)
# ---------------------------------------------------------------------------

# Created lazily to avoid importing EventBus at module import time
# when running tests. Use create_ws_app(bus) for explicit control.
_app: FastAPI | None = None


def get_app(bus: EventBus | None = None) -> FastAPI:
    """Get or create the module-level app instance."""
    global _app
    if _app is None:
        if bus is None:
            bus = EventBus()
        _app = create_ws_app(bus)
    return _app
