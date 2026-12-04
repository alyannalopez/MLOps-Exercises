#!/usr/bin/env python3
"""
genie/genie_main.py
Full-duplex voice agent orchestrator for the Raspberry Pi side.

Pipeline per turn:
    mic -> Silero VAD -> [speech_end event with utterance PCM]
         -> TCP 9002 (mlx-whisper on Mac)        -> text
         -> HTTP 9001 (OnIt A2A on Mac)          -> reply text
         -> TCP 9003 (mlx-audio Kokoro on Mac)   -> PCM stream
         -> sounddevice speaker + stdout

Full-duplex: VAD keeps running during TTS playback. If speech_start fires
mid-playback, the orchestrator closes the Kokoro socket (the Mac stops
generating), flushes the speaker buffer, and goes straight back to
_wait_for_utterance to capture the barge-in turn.

Usage:
    python genie_main.py --config ../config/genie.yaml
"""
from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

import yaml

# Local imports
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audio_io import MicCapture, SpeakerPlayback      # noqa: E402
from vad import SileroVAD, VADController               # noqa: E402
from transport import transcribe_pcm, stream_tts       # noqa: E402
from a2a_client import OnItA2AClient                   # noqa: E402
import display as disp                                 # noqa: E402


DEFAULT_CFG = Path(__file__).resolve().parent.parent / "config" / "genie.yaml"
log = logging.getLogger("genie")


# =================================================================== config
def load_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _resolve_host(cfg: dict, section: str) -> str:
    """If a section has 'host_var', resolve it to the named top-level key
    (e.g. host_var=mac_host -> mac_host value). Otherwise use 'host'."""
    sec = cfg.get(section, {}) or {}
    if "host_var" in sec:
        return cfg.get(sec["host_var"], "127.0.0.1")
    return sec.get("host", "127.0.0.1")


# =============================================================== orchestrator
class Genie:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg

        # ----- identity
        self.session_id: str = (cfg.get("session_id") or "").strip() or str(uuid.uuid4())

        # ----- subsystems
        mic_cfg = cfg.get("mic", {}) or {}
        self.mic = MicCapture(
            sample_rate=int(mic_cfg.get("sample_rate", 16000)),
            block_size=int(mic_cfg.get("block_size", 512)),
            device=mic_cfg.get("device"),
        )

        vad_cfg = cfg.get("vad", {}) or {}
        self.vad_model = SileroVAD(
            threshold=float(vad_cfg.get("threshold", 0.55)),
            sample_rate=int(mic_cfg.get("sample_rate", 16000)),
            min_speech_duration_ms=int(vad_cfg.get("min_speech_duration_ms", 250)),
            max_speech_duration_s=float(vad_cfg.get("max_speech_duration_s", 30.0)),
            silence_duration_ms=int(vad_cfg.get("silence_duration_ms", 600)),
            speech_pad_ms=int(vad_cfg.get("speech_pad_ms", 200)),
        )
        self.vad_ctrl = VADController(
            mic=self.mic,
            vad=self.vad_model,
            silence_duration_ms=int(vad_cfg.get("silence_duration_ms", 600)),
            preroll_ms=int(vad_cfg.get("speech_pad_ms", 200)),
        )
        self.run_during_playback = bool(vad_cfg.get("run_during_playback", True))
        self.vad_threshold = float(vad_cfg.get("threshold", 0.55))

        spk_cfg = cfg.get("speaker", {}) or {}
        self.speaker = SpeakerPlayback(
            sample_rate=int(spk_cfg.get("sample_rate", 24000)),
            device=spk_cfg.get("device"),
        )

        # ----- transport endpoints (resolved against mac_host)
        self.whisper_host = _resolve_host(cfg, "whisper")
        self.whisper_port = int((cfg.get("whisper") or {}).get("port", 9002))
        self.kokoro_host = _resolve_host(cfg, "kokoro")
        self.kokoro_port = int((cfg.get("kokoro") or {}).get("port", 9003))
        self.a2a_host = _resolve_host(cfg, "a2a")
        self.a2a_port = int((cfg.get("a2a") or {}).get("port", 9001))
        self.a2a_timeout_s = float((cfg.get("a2a") or {}).get("timeout_s", 120.0))
        self.a2a = OnItA2AClient(
            host=self.a2a_host,
            port=self.a2a_port,
            timeout_s=self.a2a_timeout_s,
        )

        # ----- shutdown
        self._shutdown = False

    # ------------------------------------------------------------- lifecycle
    def install_signal_handlers(self) -> None:
        def _handler(signum, _frame):
            sig_name = signal.Signals(signum).name
            log.info("got %s, shutting down", sig_name)
            self._shutdown = True
        signal.signal(signal.SIGINT, _handler)
        signal.signal(signal.SIGTERM, _handler)

    def run(self) -> int:
        self.install_signal_handlers()
        disp.boot(self.session_id, self.a2a_host)

        try:
            self.mic.start()
        except Exception as e:
            disp.error(f"mic failed to start: {e}", e)
            return 2
        try:
            self.vad_ctrl.start()
        except Exception as e:
            disp.error(f"vad failed to start: {e}", e)
            return 2

        disp.listening(self.vad_threshold)
        while not self._shutdown:
            try:
                self._turn()
            except KeyboardInterrupt:
                break
            except Exception as e:
                log.exception("turn crashed")
                disp.error(f"turn crashed: {e}", e)
                time.sleep(1.0)  # avoid tight error loop
        self._cleanup()
        return 0

    def _cleanup(self) -> None:
        disp.info("shutting down audio ...")
        try:
            self.vad_ctrl.stop()
        finally:
            self.mic.stop()
            self.speaker.stop()

    # --------------------------------------------------------------- one turn
    def _turn(self) -> None:
        # 1. block until we have an utterance
        utterance = self._wait_for_utterance()
        if utterance is None or self._shutdown:
            return

        # 2. STT
        t0 = time.monotonic()
        try:
            text = transcribe_pcm(
                self.whisper_host, self.whisper_port, utterance,
            )
        except Exception as e:
            disp.error(f"whisper failed: {e}", e)
            return
        disp.stt(text, latency_s=time.monotonic() - t0)

        if not text or not text.strip():
            disp.info("empty transcript, ignoring")
            return

        # 3. A2A
        t0 = time.monotonic()
        with disp.Spinner(f"asking OnIt @ {self.a2a_host}:{self.a2a_port}"):
            try:
                reply = self.a2a.send(text, self.session_id)
            except Exception as e:
                disp.error(f"OnIt A2A failed: {e}", e)
                return
        latency = time.monotonic() - t0
        disp.a2a_reply(reply, latency_s=latency)
        if not reply or not reply.strip():
            disp.info("empty reply, nothing to speak")
            return

        # 4. TTS + playback with barge-in
        self._speak_with_bargein(reply)

    # ---------------------------------------------------------- wait helpers
    def _wait_for_utterance(self, timeout_s: float = 60.0) -> Optional[bytes]:
        """Block until VAD emits a speech_end event with non-empty PCM.
        Returns None on shutdown or timeout."""
        deadline = time.monotonic() + timeout_s
        while not self._shutdown and time.monotonic() < deadline:
            ev = self.vad_ctrl.wait_event(timeout=0.5)
            if ev is None:
                continue
            kind = ev[0]
            if kind == "speech_start":
                disp.speech_detected()
                continue
            if kind == "speech_end":
                _, _, pcm = ev
                if pcm:
                    return pcm
                continue
        return None

    # ---------------------------------------------------------- speak + barge
    def _speak_with_bargein(self, text: str) -> None:
        """Stream TTS and play it. If VAD fires speech_start during playback,
        kill the Kokoro socket, flush the speaker, and return."""
        # Drain any stale events accumulated while waiting on OnIt.
        while self.vad_ctrl.poll() is not None:
            pass

        try:
            self.speaker.start()
        except Exception as e:
            disp.error(f"speaker failed to start: {e}", e)
            return

        cancel_event = threading.Event()
        disp.speaking()
        barged = False
        try:
            for chunk in stream_tts(
                self.kokoro_host,
                self.kokoro_port,
                text,
                cancel_event=cancel_event,
            ):
                if self._shutdown:
                    cancel_event.set()
                    break
                self.speaker.feed(chunk)

                # barge-in check: non-blocking peek at the VAD event queue
                if self.run_during_playback:
                    ev = self.vad_ctrl.poll()
                    if ev is not None and ev[0] == "speech_start":
                        disp.bargein()
                        cancel_event.set()
                        self.speaker.flush()
                        barged = True
                        break

            if not barged:
                # let the speaker drain its internal buffer
                ok = self.speaker.wait_drained(timeout_s=15.0)
                if not ok:
                    disp.warn("speaker drain timed out")
                disp.done_speaking()
        finally:
            self.speaker.stop()


# ========================================================================= main
def _setup_logging(cfg: dict) -> None:
    log_cfg = cfg.get("log", {}) or {}
    level = str(log_cfg.get("level", "INFO")).upper()
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
        stream=sys.stderr,
    )
    log_file = log_cfg.get("file")
    if log_file:
        h = logging.FileHandler(log_file)
        h.setFormatter(logging.Formatter(
            "%(asctime)s [%(name)s] %(levelname)s %(message)s"))
        logging.getLogger().addHandler(h)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=DEFAULT_CFG)
    p.add_argument("--log-level", default=None,
                   help="override config log.level (DEBUG/INFO/WARNING/ERROR)")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.log_level:
        (cfg.setdefault("log", {}) or {})["level"] = args.log_level
    _setup_logging(cfg)

    log.info("config loaded from %s", args.config)
    genie = Genie(cfg)
    return genie.run()


if __name__ == "__main__":
    sys.exit(main())
