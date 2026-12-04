"""Beshie Mac Model Server — hosts ASR, TTS, and (later) embeddings/OCR/vision.

Endpoints:
    GET  /health      — liveness probe
    POST /transcribe  — Whisper ASR (WAV in, JSON text out)
    POST /speak       — Kokoro TTS (JSON text in, WAV out)

Runs on the Mac (Apple Silicon) with MLX acceleration.
The Raspberry Pi connects over HTTP (default port 8300).

Usage:
    uvicorn model_server.server:app --host 0.0.0.0 --port 8300
"""
from __future__ import annotations

import io
import logging
import os
import time
import wave
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

log = logging.getLogger("beshie.model_server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

# ---------------------------------------------------------------------------
# Model loading (lazy — loaded once at startup)
# ---------------------------------------------------------------------------

_whisper_model = None
_kokoro_pipeline = None


def _load_whisper():
    """Load mlx-whisper model (cached).

    mlx-whisper 0.4.x API:
      - mlx_whisper.load_models.load_model(path) -> Whisper model
      - mlx_whisper.transcribe(audio, path_or_hf_repo=...) -> result dict
    """
    global _whisper_model
    if _whisper_model is None:
        model_name = os.environ.get("BESHIE_ASR_MODEL", "mlx-community/whisper-large-v3-turbo")
        log.info("loading Whisper model: %s", model_name)
        t0 = time.time()
        from mlx_whisper.load_models import load_model
        _whisper_model = load_model(model_name)
        log.info("Whisper loaded in %.1fs", time.time() - t0)
    return _whisper_model


def _load_kokoro():
    """Load Kokoro TTS pipeline (cached)."""
    global _kokoro_pipeline
    if _kokoro_pipeline is None:
        log.info("loading Kokoro TTS pipeline")
        t0 = time.time()
        from kokoro import KPipeline
        _kokoro_pipeline = KPipeline(lang_code="a")  # American English
        log.info("Kokoro loaded in %.1fs", time.time() - t0)
    return _kokoro_pipeline


# ---------------------------------------------------------------------------
# App lifecycle
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-load models at startup so the first request is fast."""
    log.info("Beshie model server starting")
    try:
        _load_whisper()
    except Exception as e:
        log.warning("Whisper pre-load failed (will retry on first request): %s", e)
    try:
        _load_kokoro()
    except Exception as e:
        log.warning("Kokoro pre-load failed (will retry on first request): %s", e)
    log.info("Beshie model server ready")
    yield
    log.info("Beshie model server shutting down")


app = FastAPI(title="Beshie Model Server", version="0.2.0", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Request/response models
# ---------------------------------------------------------------------------

class SpeakRequest(BaseModel):
    text: str
    voice: str | None = "af_bella"
    speed: float = 1.0


class TranscribeResponse(BaseModel):
    text: str
    language: str = "en"
    duration_secs: float = 0.0


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    """Health probe with explicit liveness vs readiness distinction.

    - status: "ok" means the HTTP server is alive and responding.
    - ready:  true only when BOTH models are loaded and can serve inference.
    - whisper_loaded / kokoro_loaded: individual model status.
    """
    whisper_ok = _whisper_model is not None
    kokoro_ok = _kokoro_pipeline is not None
    return {
        "status": "ok",
        "ready": whisper_ok and kokoro_ok,
        "whisper_loaded": whisper_ok,
        "kokoro_loaded": kokoro_ok,
        "timestamp": time.time(),
    }


@app.post("/transcribe", response_model=TranscribeResponse)
async def transcribe(file: UploadFile = File(...)):
    """Transcribe a WAV audio file using mlx-whisper.

    Accepts: 16-bit mono WAV, any sample rate (resampled internally).
    Returns: JSON with transcribed text.
    """
    t0 = time.time()
    audio_bytes = await file.read()
    if len(audio_bytes) < 100:
        raise HTTPException(status_code=400, detail="Audio too short")

    try:
        model = _load_whisper()
    except Exception as e:
        log.error("failed to load Whisper: %s", e)
        raise HTTPException(status_code=503, detail="ASR model unavailable")

    try:
        # Decode WAV
        with wave.open(io.BytesIO(audio_bytes), "rb") as w:
            sr = w.getframerate()
            nch = w.getnchannels()
            nframes = w.getnframes()
            raw = w.readframes(nframes)

        # Convert to float32 numpy array (mono)
        audio_np = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if nch > 1:
            audio_np = audio_np.reshape(-1, nch).mean(axis=1)

        duration = len(audio_np) / sr
        log.info("transcribing %.2fs audio at %d Hz", duration, sr)

        # Run whisper (synchronous — runs in thread pool via FastAPI)
        import asyncio
        loop = asyncio.get_event_loop()
        t_infer_start = time.perf_counter()
        result = await loop.run_in_executor(None, _run_whisper, model, audio_np, sr)
        t_infer_end = time.perf_counter()

        elapsed = time.time() - t0
        infer_ms = (t_infer_end - t_infer_start) * 1000
        overhead_ms = (elapsed * 1000) - infer_ms
        log.info("transcribed in %.2fs (inference=%.0fms, overhead=%.0fms): %s",
                 elapsed, infer_ms, overhead_ms, result["text"][:60])
        return TranscribeResponse(
            text=result["text"].strip(),
            language=result.get("language", "en"),
            duration_secs=duration,
        )
    except HTTPException:
        raise
    except Exception as e:
        log.error("transcription failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Transcription failed: {e}")


def _run_whisper(model, audio_np: np.ndarray, sr: int) -> dict[str, Any]:
    """Run whisper transcription (blocking — called in executor).

    mlx-whisper 0.4.x: transcribe() takes path_or_hf_repo, not a model object.
    We pass the model name so it can reference the cached weights.
    """
    import mlx_whisper
    model_name = os.environ.get("BESHIE_ASR_MODEL", "mlx-community/whisper-large-v3-turbo")
    result = mlx_whisper.transcribe(
        audio_np,
        path_or_hf_repo=model_name,
        fp16=False,
        language=None,  # auto-detect
    )
    return result


@app.post("/speak")
async def speak(req: SpeakRequest):
    """Synthesize speech using Kokoro TTS.

    Accepts: JSON with text, optional voice, optional speed.
    Returns: WAV audio (24 kHz mono).
    """
    t0 = time.time()
    if not req.text or not req.text.strip():
        raise HTTPException(status_code=400, detail="Empty text")

    try:
        pipeline = _load_kokoro()
    except Exception as e:
        log.error("failed to load Kokoro: %s", e)
        raise HTTPException(status_code=503, detail="TTS model unavailable")

    try:
        log.info("synthesizing %d chars (voice=%s)", len(req.text), req.voice)

        import asyncio
        loop = asyncio.get_event_loop()
        t_infer_start = time.perf_counter()
        wav_bytes = await loop.run_in_executor(
            None, _run_kokoro, pipeline, req.text, req.voice, req.speed
        )
        t_infer_end = time.perf_counter()

        elapsed = time.time() - t0
        infer_ms = (t_infer_end - t_infer_start) * 1000
        overhead_ms = (elapsed * 1000) - infer_ms
        log.info("synthesized in %.2fs (inference=%.0fms, overhead=%.0fms, %d bytes)",
                 elapsed, infer_ms, overhead_ms, len(wav_bytes))
        return Response(content=wav_bytes, media_type="audio/wav")
    except HTTPException:
        raise
    except Exception as e:
        log.error("synthesis failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Synthesis failed: {e}")


def _run_kokoro(pipeline, text: str, voice: str | None, speed: float) -> bytes:
    """Run Kokoro TTS (blocking — called in executor). Returns WAV bytes."""
    import soundfile as sf

    generator = pipeline(text, voice=voice or "af_bella")
    chunks = []
    for i, (gs, ts, audio) in enumerate(generator):
        chunks.append(audio)

    if not chunks:
        raise RuntimeError("Kokoro produced no audio")

    audio_np = np.concatenate(chunks)
    sample_rate = 24000  # Kokoro outputs at 24 kHz

    # Encode to WAV
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)  # 16-bit
        w.setframerate(sample_rate)
        # Convert float [-1, 1] to int16
        audio_int16 = (np.clip(audio_np, -1.0, 1.0) * 32767).astype(np.int16)
        w.writeframes(audio_int16.tobytes())

    return buf.getvalue()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("BESHIE_PORT", "8300"))
    uvicorn.run(app, host="0.0.0.0", port=port)
