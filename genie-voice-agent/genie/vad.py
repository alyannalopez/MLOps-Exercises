#!/usr/bin/env python3
"""
genie/vad.py
Silero VAD wrapper + controller that emits speech_start / speech_end events
and the captured utterance PCM. The controller keeps a pre-roll ring buffer
so the first 200-300 ms of detected speech is not clipped.

Event tuples pushed onto the public .events queue:
    ("speech_start", float monotonic_ts)
    ("speech_end",   float monotonic_ts, bytes utterance_pcm_int16)
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Optional, Tuple

import numpy as np


log = logging.getLogger("vad")


class SileroVAD:
    """Thin wrapper around silero_vad.load_silero_vad()."""

    def __init__(
        self,
        threshold: float = 0.55,
        sample_rate: int = 16000,
        min_speech_duration_ms: int = 250,
        max_speech_duration_s: float = 30.0,
        silence_duration_ms: int = 600,
        speech_pad_ms: int = 200,
    ) -> None:
        from silero_vad import load_silero_vad  # heavy import deferred

        self.model = load_silero_vad()
        self.threshold = threshold
        self.sample_rate = sample_rate
        self.min_speech_duration_ms = min_speech_duration_ms
        self.max_speech_duration_s = max_speech_duration_s
        self.silence_duration_ms = silence_duration_ms
        self.speech_pad_ms = speech_pad_ms

        # Silero v5 expects 512 samples (32 ms) at 16 kHz.
        self.frame_size = 512

    def speech_prob(self, samples_f32: np.ndarray) -> float:
        if samples_f32.size < self.frame_size:
            return 0.0
        import torch
        t = torch.from_numpy(samples_f32[: self.frame_size])
        with torch.no_grad():
            return float(self.model(t, self.sample_rate).item())


class VADController:
    """Reads PCM chunks from a MicCapture, runs Silero per frame, and emits
    speech_start / speech_end events on a thread-safe queue.

    Keeps a rolling pre-roll buffer of the last `speech_pad_ms` milliseconds
    so detected speech starts with its onset rather than mid-phoneme.
    """

    IDLE = "idle"
    SPEECH = "speech"

    def __init__(
        self,
        mic,
        vad: SileroVAD,
        silence_duration_ms: Optional[int] = None,
        preroll_ms: Optional[int] = None,
    ) -> None:
        self.mic = mic
        self.vad = vad
        self.silence_duration_s = (silence_duration_ms or vad.silence_duration_ms) / 1000.0
        preroll_ms = preroll_ms if preroll_ms is not None else vad.speech_pad_ms
        # bytes per preroll_ms
        bytes_per_ms = 2 * (vad.sample_rate // 1000)  # int16 mono
        self.preroll_bytes = max(0, int(preroll_ms * bytes_per_ms))
        self.events: "queue.Queue[Tuple]" = queue.Queue(maxsize=64)
        self.state = self.IDLE
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._silence_since: Optional[float] = None
        self._speech_started_at: Optional[float] = None
        self._preroll = bytearray()
        self._utterance = bytearray()

    # ---------------------------------------------------------------- lifecycle
    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True, name="vad")
        self._thread.start()
        log.info(
            "vad started (threshold=%.2f, silence=%dms, preroll=%dB)",
            self.vad.threshold,
            int(self.silence_duration_s * 1000),
            self.preroll_bytes,
        )

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

    # ------------------------------------------------------------- public events
    def poll(self, timeout: float = 0.0) -> Optional[Tuple]:
        """Non-blocking or short-timeout peek at the next event."""
        try:
            return self.events.get(timeout=timeout)
        except queue.Empty:
            return None

    def wait_event(self, timeout: Optional[float] = None) -> Optional[Tuple]:
        try:
            return self.events.get(timeout=timeout)
        except queue.Empty:
            return None

    # -------------------------------------------------------------------- loop
    def _loop(self) -> None:
        while not self._stop.is_set():
            pcm = self.mic.get(timeout=0.1)
            if pcm is None:
                continue
            # maintain preroll ring buffer regardless of state
            self._preroll.extend(pcm)
            if len(self._preroll) > self.preroll_bytes:
                del self._preroll[: len(self._preroll) - self.preroll_bytes]

            arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
            prob = self.vad.speech_prob(arr)
            now = time.monotonic()
            is_speech = prob >= self.vad.threshold

            if is_speech:
                if self.state == self.IDLE:
                    # transition into speech
                    self.state = self.SPEECH
                    self._speech_started_at = now
                    self._silence_since = None
                    # seed utterance with preroll + this frame
                    self._utterance = bytearray(self._preroll)
                    self._utterance.extend(pcm)
                    self._push(("speech_start", now, prob))
                else:
                    # still speaking: append + clear silence counter
                    self._utterance.extend(pcm)
                    self._silence_since = None
            else:
                if self.state == self.SPEECH:
                    # in-speech silence - keep collecting so trailing words
                    # that pause briefly (like "um") are not split.
                    self._utterance.extend(pcm)
                    if self._silence_since is None:
                        self._silence_since = now
                    elif (now - self._silence_since) >= self.silence_duration_s:
                        # also enforce min speech duration
                        dur = now - (self._speech_started_at or now)
                        if dur * 1000 >= self.vad.min_speech_duration_ms:
                            self._push((
                                "speech_end",
                                now,
                                bytes(self._utterance),
                            ))
                        else:
                            log.debug("discarding short utterance (%.0fms)", dur * 1000)
                        # reset
                        self.state = self.IDLE
                        self._utterance = bytearray()
                        self._silence_since = None
                        self._speech_started_at = None

            # safety cap: don't let a stuck "speech" state run forever
            if (
                self.state == self.SPEECH
                and self._speech_started_at is not None
                and (now - self._speech_started_at) >= self.vad.max_speech_duration_s
            ):
                log.warning("max speech duration reached, forcing speech_end")
                self._push(("speech_end", now, bytes(self._utterance)))
                self.state = self.IDLE
                self._utterance = bytearray()
                self._silence_since = None
                self._speech_started_at = None

    def _push(self, ev: Tuple) -> None:
        try:
            self.events.put_nowait(ev)
        except queue.Full:
            # drop oldest event to make room - barge-in safety
            try:
                self.events.get_nowait()
            except queue.Empty:
                pass
            try:
                self.events.put_nowait(ev)
            except queue.Full:
                log.warning("event queue full, dropping %s", ev[0])
