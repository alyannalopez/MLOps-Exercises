#!/usr/bin/env python3
"""
mac/whisper_server.py
TCP server that accepts 16 kHz mono int16 PCM from Genie (the Pi),
runs mlx-whisper, and returns a UTF-8 JSON {"text": "..."} reply.

Wire protocol:
    Pi  -> Mac : raw 16-bit little-endian PCM frames (mono, 16 kHz)
    Pi  -> Mac : TCP half-close (FIN) signals end-of-utterance
    Mac -> Pi  : 4-byte big-endian length prefix + UTF-8 JSON body
    Mac -> Pi  : close socket

Error path:
    Mac -> Pi  : 4-byte big-endian length = 0xFFFFFFFF + UTF-8 error text, then close

Run standalone:
    python whisper_server.py --config ../config/mac.yaml
"""
from __future__ import annotations

import argparse
import json
import logging
import socket
import struct
import sys
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import yaml


DEFAULT_CFG = Path(__file__).resolve().parent.parent / "config" / "mac.yaml"
log = logging.getLogger("whisper_server")


# ---------------------------------------------------------------------------
# Whisper engine - lazily loaded so the import cost is paid once per process.
# ---------------------------------------------------------------------------
class WhisperEngine:
    def __init__(self, model: str, language: str, beam_size: int, initial_prompt: str) -> None:
        import mlx_whisper  # heavy import deferred
        self._mlx = mlx_whisper
        self.model = model
        self.language = language
        # mlx-whisper API NOTE: beam_size=None means greedy (the only mode
        # implemented). ANY non-None value (even 1) raises
        # NotImplementedError("Beam search decoder is not yet implemented").
        # This differs from openai-whisper where beam_size=1 means greedy.
        # We do NOT pass beam_size to transcribe() at all.
        self.initial_prompt = initial_prompt
        log.info("loading mlx-whisper model %s ...", model)
        # warm the cache by transcribing 1s of silence
        silence = np.zeros(16000, dtype=np.float32)
        self._transcribe(silence)
        log.info("whisper ready")

    def _transcribe(self, audio_f32: np.ndarray) -> str:
        kwargs = {
            "path_or_hf_repo": self.model,
            "language": self.language,
            # deliberately omit beam_size: mlx-whisper defaults to None=greedy.
            # Passing beam_size=1 or any non-None value raises NotImplementedError.
        }
        if self.initial_prompt:
            kwargs["initial_prompt"] = self.initial_prompt
        result = self._mlx.transcribe(audio_f32, **kwargs)
        # mlx-whisper returns {"text": "...", "segments": [...], "language": "..."}
        text = (result.get("text") or "").strip()
        return text

    def transcribe_pcm_bytes(self, pcm: bytes, sample_rate: int) -> str:
        if sample_rate != 16000:
            # downsample from common rates; for anything exotic, prefer librosa upstream.
            raise ValueError(f"expected 16 kHz PCM, got {sample_rate} Hz")
        if not pcm:
            return ""
        arr = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        if arr.size == 0:
            return ""
        return self._transcribe(arr)


# ---------------------------------------------------------------------------
# TCP server
# ---------------------------------------------------------------------------
def _send_msg(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(struct.pack(">I", len(payload)) + payload)


def _send_error(sock: socket.socket, msg: str) -> None:
    body = msg.encode("utf-8", errors="replace")
    try:
        # 0xFFFFFFFF marker + 4-byte length + UTF-8 body
        # (matches genie/transport.py transcribe_pcm error path)
        sock.sendall(
            struct.pack(">I", 0xFFFFFFFF)
            + struct.pack(">I", len(body))
            + body
        )
    except OSError:
        pass


def handle_client(conn: socket.socket, addr, engine: WhisperEngine, sample_rate: int) -> None:
    log.info("conn from %s", addr)
    chunks: list[bytes] = []
    try:
        while True:
            data = conn.recv(8192)
            if not data:
                break
            chunks.append(data)
    except OSError as e:
        log.warning("recv err from %s: %s", addr, e)
        _send_error(conn, f"recv error: {e}")
        return

    pcm = b"".join(chunks)
    log.info("got %d bytes PCM (%.2f s) from %s", len(pcm), len(pcm) / 32000.0, addr)
    try:
        text = engine.transcribe_pcm_bytes(pcm, sample_rate)
    except Exception as e:
        log.exception("transcribe failed")
        _send_error(conn, f"transcribe error: {e}")
        return

    body = json.dumps({"text": text, "language": engine.language}).encode("utf-8")
    try:
        _send_msg(conn, body)
    except OSError as e:
        log.warning("send err to %s: %s", addr, e)
    finally:
        log.info("done %s -> %r", addr, text[:120])


def serve(host: str, port: int, engine: WhisperEngine, sample_rate: int) -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(8)
    log.info("whisper_server listening on %s:%d", host, port)
    try:
        while True:
            conn, addr = srv.accept()
            conn.settimeout(120)  # hard cap per utterance
            t = threading.Thread(
                target=handle_client,
                args=(conn, addr, engine, sample_rate),
                daemon=True,
            )
            t.start()
    except KeyboardInterrupt:
        log.info("shutting down")
    finally:
        srv.close()


# ---------------------------------------------------------------------------
# Config + entrypoint
# ---------------------------------------------------------------------------
def load_config(path: Optional[Path]) -> dict:
    if path is None:
        path = DEFAULT_CFG
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=DEFAULT_CFG)
    p.add_argument("--host", default=None)
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args()

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
        stream=sys.stdout,
    )

    cfg = load_config(args.config)
    wcfg = cfg.get("whisper", {}) or {}
    host = args.host or cfg.get("host", "0.0.0.0")
    port = args.port or int(wcfg.get("port", 9002))

    engine = WhisperEngine(
        model=wcfg.get("model", "mlx-community/whisper-small-mlx-q4"),
        language=wcfg.get("language", "en"),
        beam_size=int(wcfg.get("beam_size", 5)),
        initial_prompt=wcfg.get("initial_prompt", "") or "",
    )
    serve(host, port, engine, sample_rate=int(wcfg.get("sample_rate", 16000)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
