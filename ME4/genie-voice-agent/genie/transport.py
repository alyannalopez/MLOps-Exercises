#!/usr/bin/env python3
"""
genie/transport.py
TCP clients for the two Mac-side services:

  transcribe_pcm(host, port, pcm_bytes) -> str
     Sends 16 kHz mono int16 PCM to mac/whisper_server.py, returns the
     transcribed UTF-8 text.

  stream_tts(host, port, text, on_chunk, cancel_event) -> Iterator[bytes]
     Sends UTF-8 text to mac/kokoro_server.py, yields int16 PCM bytes as
     they arrive. Stops early (closes the socket) when cancel_event is set,
     which is how barge-in is implemented.
"""
from __future__ import annotations

import json
import logging
import socket
import struct
import threading
from typing import Callable, Iterator, Optional


log = logging.getLogger("transport")


def _recv_exact(sock: socket.socket, n: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def transcribe_pcm(
    host: str,
    port: int,
    pcm_bytes: bytes,
    connect_timeout_s: float = 5.0,
    read_timeout_s: float = 60.0,
) -> str:
    """Send PCM to mac/whisper_server, return transcript text.

    Protocol (matches mac/whisper_server.py):
        client -> server: raw int16 PCM
        client -> server: TCP half-close (FIN)
        server -> client: 4-byte big-endian length + UTF-8 JSON body
                         (or 0xFFFFFFFF length + UTF-8 error text)
    """
    if not pcm_bytes:
        return ""
    log.debug("STT connect %s:%d, pcm=%d bytes (%.2fs)",
              host, port, len(pcm_bytes), len(pcm_bytes) / 32000.0)
    with socket.create_connection((host, port), timeout=connect_timeout_s) as s:
        s.settimeout(read_timeout_s)
        s.sendall(pcm_bytes)
        s.shutdown(socket.SHUT_WR)  # FIN -> server transcribes

        header = _recv_exact(s, 4)
        if header is None:
            raise RuntimeError("whisper server closed without replying")
        (length,) = struct.unpack(">I", header)
        if length == 0xFFFFFFFF:
            # error path: read variable-length error text
            err_header = _recv_exact(s, 4)
            err_len = struct.unpack(">I", err_header)[0] if err_header else 0
            err_body = _recv_exact(s, err_len) if err_len else b""
            raise RuntimeError(
                "whisper error: " + err_body.decode("utf-8", errors="replace")
            )
        body = _recv_exact(s, length)
        if body is None:
            raise RuntimeError("whisper server truncated reply")
        payload = json.loads(body.decode("utf-8"))
        text = (payload.get("text") or "").strip()
        log.debug("STT result: %r", text[:120])
        return text


def stream_tts(
    host: str,
    port: int,
    text: str,
    on_chunk: Optional[Callable[[bytes], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    connect_timeout_s: float = 5.0,
    chunk_timeout_s: float = 30.0,
) -> Iterator[bytes]:
    """Stream 24 kHz int16 PCM from mac/kokoro_server.

    Protocol (matches mac/kokoro_server.py):
        client -> server: 4-byte big-endian length + UTF-8 text
        server -> client: raw int16 PCM frames until server closes
    """
    encoded = text.encode("utf-8")
    if not encoded:
        return
    log.debug("TTS connect %s:%d, text=%d bytes", host, port, len(encoded))
    with socket.create_connection((host, port), timeout=connect_timeout_s) as s:
        s.sendall(struct.pack(">I", len(encoded)) + encoded)
        s.settimeout(0.5)  # short so we can poll cancel_event between recvs
        total = 0
        while True:
            if cancel_event is not None and cancel_event.is_set():
                log.info("TTS cancelled (barge-in), closing socket after %d bytes", total)
                # close -> server's sendall() raises BrokenPipeError -> stops gen
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                break
            try:
                chunk = s.recv(8192)
            except socket.timeout:
                continue
            except OSError as e:
                log.warning("TTS recv err: %s", e)
                break
            if not chunk:
                break
            total += len(chunk)
            if on_chunk is not None:
                on_chunk(chunk)
            yield chunk
        log.debug("TTS stream done, %d bytes (%.2fs)", total, total / 48000.0)
