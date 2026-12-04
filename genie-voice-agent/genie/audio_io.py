#!/usr/bin/env python3
"""
genie/audio_io.py
sounddevice wrappers for the Pi side:
  - MicCapture:    continuous 16 kHz mono int16 capture into a queue.
  - SpeakerPlayback: int16 PCM playback from an internal byte buffer.

Both use the sounddevice callback API so audio I/O never blocks the
orchestrator thread.

MicCapture handles USB mics that don't natively support 16 kHz (most USB
mics only do 48 kHz / 44.1 kHz): it tries the target rate first, then falls
back to a list of common native rates with software resampling via
scipy.signal.resample_poly.
"""
from __future__ import annotations

import logging
import queue
import threading
from math import gcd
from typing import Optional

import numpy as np
import sounddevice as sd


log = logging.getLogger("audio_io")


# ---------------------------------------------------------------------------
# Mic
# ---------------------------------------------------------------------------
class MicCapture:
    """Continuously captures int16 mono frames at `sample_rate` into an
    internal queue.

    If the device rejects `sample_rate` (common for USB mics that only
    support 48 kHz), automatically retries the rates in `fallback_rates`
    with software resampling back to `sample_rate`. The queue always
    contains data at `sample_rate` regardless of the device's actual rate.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        block_size: int = 512,
        device: Optional[int | str] = None,
        dtype: str = "int16",
        fallback_rates: tuple[int, ...] = (48000, 44100),
    ) -> None:
        self.sample_rate = sample_rate          # output rate (what VAD/Whisper see)
        self.block_size = block_size             # output block size (at sample_rate)
        self.device = device
        self.dtype = dtype
        self.fallback_rates = fallback_rates
        self.queue: "queue.Queue[bytes]" = queue.Queue(maxsize=400)
        self._stream: Optional[sd.RawInputStream] = None
        self._overflow = 0
        # resampling state (None when no resampling needed)
        self._actual_rate: Optional[int] = None
        self._resample_fn = None
        self._up: int = 1
        self._down: int = 1

    # ------------------------------------------------------------------ start
    def start(self) -> None:
        """Try target rate, then fallbacks with resampling."""
        rates_to_try = [self.sample_rate] + [
            r for r in self.fallback_rates if r != self.sample_rate
        ]
        last_err: Exception = RuntimeError("no rates tried")
        for sr in rates_to_try:
            native_block = max(1, int(self.block_size * sr / self.sample_rate))
            try:
                self._stream = sd.RawInputStream(
                    samplerate=sr,
                    blocksize=native_block,
                    dtype=self.dtype,
                    channels=1,
                    device=self.device,
                    callback=self._callback,
                )
                self._stream.start()
            except sd.PortAudioError as e:
                log.debug("mic: %d Hz rejected by device %s: %s", sr, self.device, e)
                last_err = e
                continue
            self._actual_rate = sr
            if sr == self.sample_rate:
                log.info("mic opened at %d Hz (native)", sr)
            else:
                self._setup_resample(sr, self.sample_rate)
                log.info(
                    "mic opened at %d Hz, resampling -> %d Hz (ratio %d:%d)",
                    sr, self.sample_rate, self._down, self._up,
                )
            log.info(
                "mic ready: device=%s output_sr=%d block=%d",
                self.device, self.sample_rate, self.block_size,
            )
            return
        raise last_err

    def _setup_resample(self, from_rate: int, to_rate: int) -> None:
        """Lazy-import scipy and configure resample_poly up/down factors."""
        try:
            from scipy.signal import resample_poly as _rp
        except ImportError as e:
            raise ImportError(
                "scipy is required for mic resampling "
                f"({from_rate} Hz -> {to_rate} Hz). "
                "Install it: pip install scipy"
            ) from e
        g = gcd(from_rate, to_rate)
        self._up = to_rate // g
        self._down = from_rate // g
        self._resample_fn = _rp

    # -------------------------------------------------------------- callback
    def _callback(self, indata, frames, time_info, status) -> None:
        if status:
            self._overflow += 1
            if self._overflow % 20 == 0:
                log.warning("mic overflow #%d (status=%s)", self._overflow, status)

        if self._resample_fn is not None:
            # bytes -> float32 -> resample -> int16 -> bytes
            arr = np.frombuffer(indata, dtype=np.int16).astype(np.float32) / 32768.0
            resampled = self._resample_fn(arr, self._up, self._down)
            clipped = np.clip(resampled, -1.0, 1.0)
            out_bytes = (clipped * 32767.0).astype(np.int16).tobytes()
        else:
            out_bytes = bytes(indata)

        try:
            self.queue.put_nowait(out_bytes)
        except queue.Full:
            pass  # drop newest frame

    # ------------------------------------------------------------------ ops
    def get(self, timeout: float = 0.1) -> Optional[bytes]:
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as e:
                log.warning("mic stop err: %s", e)
            self._stream = None


# ---------------------------------------------------------------------------
# Speaker
# ---------------------------------------------------------------------------
class SpeakerPlayback:
    """Plays int16 mono PCM at sample_rate. Maintains an internal byte buffer
    that the orchestrator feeds via .feed(); the PortAudio callback drains it.

    Barge-in is implemented by .flush() which clears the buffer under lock so
    the next callback writes silence to the speaker.
    """

    def __init__(
        self,
        sample_rate: int = 24000,
        device: Optional[int | str] = None,
        latency: str = "low",
    ) -> None:
        self.sample_rate = sample_rate
        self.device = device
        self.latency = latency
        self._buf = bytearray()
        self._lock = threading.Lock()
        self._stream: Optional[sd.OutputStream] = None
        self._drained = threading.Event()

    def start(self) -> None:
        self._stream = sd.OutputStream(
            samplerate=self.sample_rate,
            dtype="int16",
            channels=1,
            device=self.device,
            latency=self.latency,
            callback=self._callback,
        )
        self._stream.start()
        self._drained.clear()
        log.info("speaker started: device=%s sr=%d", self.device, self.sample_rate)

    def _callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        needed = frames * 2  # bytes
        with self._lock:
            have = len(self._buf)
            if have >= needed:
                chunk = bytes(self._buf[:needed])
                del self._buf[:needed]
                outdata[:, 0] = np.frombuffer(chunk, dtype=np.int16)
            elif have > 0:
                outdata[:] = 0
                chunk = bytes(self._buf[:have])
                del self._buf[:]
                outdata[: have // 2, 0] = np.frombuffer(chunk, dtype=np.int16)
            else:
                outdata[:] = 0
                self._drained.set()

    def feed(self, pcm_bytes: bytes) -> None:
        if not pcm_bytes:
            return
        with self._lock:
            self._buf.extend(pcm_bytes)
            self._drained.clear()

    def flush(self) -> None:
        """Drop everything queued but not yet played. Used on barge-in."""
        with self._lock:
            self._buf.clear()
            self._drained.set()
        log.info("speaker buffer flushed")

    def wait_drained(self, timeout_s: float = 30.0) -> bool:
        """Block until the internal buffer is empty (or timeout)."""
        return self._drained.wait(timeout=timeout_s)

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as e:
                log.warning("speaker stop err: %s", e)
            self._stream = None
        self.flush()


def list_devices() -> None:
    """Print all PortAudio devices to stdout. Helper for setup."""
    print(sd.query_devices())
