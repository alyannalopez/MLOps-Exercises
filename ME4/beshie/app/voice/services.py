"""Beshie voice services — Pipecat FrameProcessor adapters for the Mac model server.

WhisperHTTPSTTService  -> POST /transcribe  (mlx-whisper on Mac)
KokoroHTTPTTSService   -> POST /speak       (Kokoro KPipeline on Mac)

Both are subclasses of pipecat's SegmentedSTTService / TTSService base
classes so they drop straight into a Pipeline.

Ported from Genie's services.py with Beshie naming and logging.
Adapted for pipecat 1.15.0 (SegmentedSTTService queue-based architecture).
"""
from __future__ import annotations

import asyncio
import io
import logging
import wave
from typing import Any, AsyncGenerator

import httpx
import numpy as np

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    TranscriptionFrame,
    TTSAudioRawFrame,
)
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.services.tts_service import TTSService

log = logging.getLogger("beshie.voice")


class WhisperHTTPSTTService(SegmentedSTTService):
    """STT service that sends VAD-segmented WAV to the Mac /transcribe endpoint.

    Extends SegmentedSTTService so that:
    - Audio is buffered between VAD start/stop events (handled by base class).
    - run_stt() is called once per utterance with a WAV container.
    - Trailing silence (default 0.5s) is appended to prevent Whisper
      dropping the last word (handled by base class).
    - wants_wav_segments=True — the server expects WAV.

    The base class's _segment_task_handler calls run_stt() in a dedicated
    asyncio task, so a slow transcription does not block the audio pipeline.
    """

    def __init__(
        self,
        *,
        base_url: str,
        sample_rate: int = 16000,
        language: str = "en",
        timeout: float = 30.0,
        trailing_silence_secs: float = 0.5,
        **kwargs,
    ):
        super().__init__(
            name="WhisperHTTP",
            sample_rate=sample_rate,
            trailing_silence_secs=trailing_silence_secs,
            **kwargs,
        )
        self._base_url = base_url.rstrip("/")
        self._language = language
        self._timeout = timeout
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=5.0),
        )
        # Satisfy STTSettings validation
        self._settings.model = "mlx-whisper-large-v3-turbo"
        self._settings.language = language

    @property
    def wants_wav_segments(self) -> bool:
        """Server expects WAV container."""
        return True

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Transcribe a WAV segment via the Mac model server.

        Args:
            audio: WAV-encoded bytes (16-bit signed LE, mono, 16 kHz).
                   The base class wraps PCM in WAV before calling this.

        Yields:
            TranscriptionFrame on success, ErrorFrame on failure.
        """
        try:
            # Quick duration check — skip segments shorter than 200ms
            audio_data_len = len(audio) - 44  # subtract WAV header
            duration_secs = audio_data_len / (16000 * 2)
            if duration_secs < 0.2:
                log.debug("skipping short segment: %.2fs", duration_secs)
                return

            log.debug("sending %.2fs audio to %s/transcribe", duration_secs, self._base_url)
            resp = await self._client.post(
                f"{self._base_url}/transcribe",
                files={"file": ("audio.wav", audio, "application/octet-stream")},
            )
            resp.raise_for_status()
            data = resp.json()
            text = (data.get("text") or "").strip()

            if text:
                log.info("transcribed: %s", text[:80])
                yield TranscriptionFrame(
                    text=text,
                    user_id="user",
                    timestamp="",
                    language=self._language,
                    finalized=True,
                )
            else:
                log.debug("empty transcription result")

        except httpx.ConnectError as exc:
            log.error("STT connection failed: %s", exc)
            yield ErrorFrame(
                error=f"Cannot reach model server at {self._base_url}",
                fatal=False,
                exception=exc,
            )
        except httpx.TimeoutException as exc:
            log.error("STT timeout after %.1fs: %s", self._timeout, exc)
            yield ErrorFrame(
                error="Model server transcription timed out",
                fatal=False,
                exception=exc,
            )
        except httpx.HTTPStatusError as exc:
            log.error("STT HTTP %d: %s", exc.response.status_code, exc)
            yield ErrorFrame(
                error=f"Model server returned HTTP {exc.response.status_code}",
                fatal=False,
                exception=exc,
            )
        except Exception as exc:
            log.error("STT unexpected error: %s", exc)
            yield ErrorFrame(
                error=f"Transcription failed: {exc}",
                fatal=False,
                exception=exc,
            )

    async def close(self):
        """Close the HTTP client."""
        if not self._client.is_closed:
            await self._client.aclose()


class KokoroHTTPTTSService(TTSService):
    """TTS service that POSTs text to the Mac /speak endpoint and yields
    TTSAudioRawFrame chunks. Uses Kokoro KPipeline on the server side.

    Barge-in / interruption:
    When the base class handles an InterruptionFrame, it calls
    _interrupt_audio_contexts() which removes active audio contexts.
    Our cancel() override additionally cancels any in-flight HTTP request
    so the Mac server can stop synthesizing.
    """

    def __init__(
        self,
        *,
        base_url: str,
        sample_rate: int = 24000,
        voice: str | None = None,
        timeout: float = 30.0,
        **kwargs,
    ):
        super().__init__(name="KokoroHTTP", sample_rate=sample_rate, **kwargs)
        self._base_url = base_url.rstrip("/")
        self._voice = voice or "af_bella"
        self._timeout = timeout
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=5.0),
        )
        # Track in-flight request for cancellation on barge-in
        self._active_request: asyncio.Task | None = None
        # Satisfy TTSSettings validation
        self._settings.model = "kokoro-0.9.4"
        self._settings.voice = self._voice
        self._settings.language = "en"

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Synthesize speech for the given text.

        Args:
            text: Text to synthesize.
            context_id: Unique identifier for this TTS context.

        Yields:
            TTSAudioRawFrame with the synthesized audio, or ErrorFrame on failure.
        """
        try:
            payload: dict[str, Any] = {"text": text}
            if self._voice:
                payload["voice"] = self._voice

            log.debug("synthesizing (%d chars) via %s/speak", len(text), self._base_url)
            resp = await self._client.post(
                f"{self._base_url}/speak",
                json=payload,
            )
            resp.raise_for_status()
            wav_bytes = resp.content

            # Parse WAV header to extract raw PCM
            with wave.open(io.BytesIO(wav_bytes), "rb") as w:
                sr = w.getframerate()
                nch = w.getnchannels()
                frames = w.getnframes()
                raw = w.readframes(frames)

            duration = len(raw) / (sr * nch * 2)
            log.debug("synthesized %.1fs audio at %d Hz", duration, sr)

            yield TTSAudioRawFrame(
                audio=raw,
                sample_rate=sr,
                num_channels=nch,
                context_id=context_id,
            )

        except httpx.ConnectError as exc:
            log.error("TTS connection failed: %s", exc)
            yield ErrorFrame(
                error=f"Cannot reach model server at {self._base_url}",
                fatal=False,
                exception=exc,
            )
        except httpx.TimeoutException as exc:
            log.error("TTS timeout after %.1fs", self._timeout)
            yield ErrorFrame(
                error="Model server synthesis timed out",
                fatal=False,
                exception=exc,
            )
        except httpx.HTTPStatusError as exc:
            log.error("TTS HTTP %d: %s", exc.response.status_code, exc)
            yield ErrorFrame(
                error=f"Model server returned HTTP {exc.response.status_code}",
                fatal=False,
                exception=exc,
            )
        except Exception as exc:
            log.error("TTS unexpected error: %s", exc)
            yield ErrorFrame(
                error=f"Speech synthesis failed: {exc}",
                fatal=False,
                exception=exc,
            )

    async def cancel(self, frame):
        """Cancel TTS on barge-in. Stops the audio context task (base class)
        and closes the current HTTP connection so the Mac can stop work."""
        await super().cancel(frame)
        # Close the HTTP client to abort any in-flight request.
        # A new client is created lazily on the next synthesis.
        if not self._client.is_closed:
            await self._client.aclose()
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._timeout, connect=5.0),
            )

    async def close(self):
        """Close the HTTP client on pipeline shutdown."""
        if not self._client.is_closed:
            await self._client.aclose()
