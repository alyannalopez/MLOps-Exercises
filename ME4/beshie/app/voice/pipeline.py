"""Beshie pipeline — Pipecat-native full-duplex voice assistant.

Architecture (each stage is a separate Pipecat component):

  transport.input()   — mic capture → InputAudioRawFrame
    → WhisperHTTPSTTService — SegmentedSTTService, VAD-gated, calls Mac /transcribe
      → VoiceRAGRouter      — M1-I: intercepts document questions BEFORE the
                               user aggregator (which consumes TranscriptionFrames);
                               grounded answers are emitted as LLM response frames
      → LLMUserAggregator   — collects TranscriptionFrame → LLMContext
        → OpenRouterLLMService — LLM reasoning + tool calling
          → KokoroHTTPTTSService — HTTP POST to Mac /speak
            → transport.output() — speaker playback, 24kHz mono
              → LLMAssistantAggregator — collects LLM text for context

Key design decisions (ported from Genie, adapted for pipecat 1.15.0):
  • Native Pipecat Pipeline/PipelineWorker/WorkerRunner — no hand-rolled loop.
  • Each stage is a distinct FrameProcessor — no monolithic agent class.
  • VAD is passed to LLMUserAggregatorParams (NOT a pipeline stage).
  • SegmentedSTTService receives VAD events via broadcast from LLMUserAggregator.
  • LLMContext manages conversational history with user/assistant aggregators.
  • Interruptions: VAD detects speech during assistant turn → aggregator
    cancels the current turn → new transcription begins.
  • MCP tools are stubbed in M1-A; real MCP integration arrives in M2.

M1-A scope: pipeline skeleton, config, conversation state, tests.
M1-B: ASR/TTS wiring verified against live Mac model server.
M2: MCP client + document/web servers.

Run:
  PYTHONPATH=. .venv/bin/python -m app.main
"""
from __future__ import annotations

import asyncio
import logging
import sys

from pipecat.audio.vad.silero import SileroVADAnalyzer, VADParams
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, PipelineParams
from pipecat.workers.runner import WorkerRunner
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregatorParams,
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
    EmptyUserTurnConfig,
)
from pipecat.services.openrouter.llm import OpenRouterLLMService
from pipecat.transports.local.audio import (
    LocalAudioTransport,
    LocalAudioTransportParams,
)
from pipecat.processors.frame_processor import (
    FrameDirection,
    FrameProcessor,
)
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    InputAudioRawFrame,
    StartFrame,
)

from app.config import Config
from app.voice.services import WhisperHTTPSTTService, KokoroHTTPTTSService
from app.agent.conversation import build_system_prompt, ConversationState

log = logging.getLogger("beshie.pipeline")


# ---------------------------------------------------------------------------
# Mic auto-detection
# ---------------------------------------------------------------------------

def _detect_mic() -> int:
    """Auto-detect microphone: prefer USB/wireless, fall back to built-in."""
    import pyaudio
    pa = pyaudio.PyAudio()
    mic_idx = -1
    for i in range(pa.get_device_count()):
        dev = pa.get_device_info_by_index(i)
        if dev["maxInputChannels"] < 1:
            continue
        name = dev["name"].lower()
        if "th30" in name or "usb" in name or "wireless" in name:
            mic_idx = i
            break
        elif "microphone" in name or "air" in name:
            if mic_idx == -1:
                mic_idx = i
    dev_name = pa.get_device_info_by_index(mic_idx)["name"]
    pa.terminate()
    if mic_idx == -1:
        raise RuntimeError(
            "No microphone found. Set BESHIE_MIC_DEVICE in .env "
            "to the index of your desired input device."
        )
    log.info("Auto-detected mic: %s (device %d)", dev_name, mic_idx)
    return mic_idx


# ---------------------------------------------------------------------------
# Resampling audio input (handles mics that don't support 16 kHz natively)
# ---------------------------------------------------------------------------

class ResamplingAudioInput(FrameProcessor):
    """Captures audio at the mic's native sample rate and resamples to 16 kHz.

    Some USB microphones (e.g. Fifine) only support 44.1/48 kHz and reject
    16 kHz with "Invalid sample rate". This processor opens the device at its
    native rate, then linearly interpolates each frame down to 16 kHz so the
    rest of the pipeline (VAD, STT) receives the expected sample rate.

    IMPORTANT (pipecat 1.15.0): a *source* FrameProcessor's ``process_frame``
    is NOT invoked by the pipeline worker for the StartFrame — the worker
    feeds lifecycle frames through its internal source machinery. So we CANNOT
    rely on ``process_frame`` to open the mic. Instead we open the device
    synchronously in ``__init__`` and drive capture from an explicit task that
    is started by ``main.py`` (``await audio_input.start_capture()``) and
    cancelled on shutdown (``await audio_input.stop_capture()``). Audio frames
    are pushed downstream directly from the capture loop.
    """

    def __init__(self, device_index: int, native_rate: int, target_rate: int = 16000):
        super().__init__()
        self._device_index = device_index
        self._native_rate = native_rate
        self._target_rate = target_rate
        self._ratio = native_rate / target_rate  # samples_in per sample_out
        self._task: asyncio.Task | None = None
        self._running = False
        self._loop: asyncio.AbstractEventLoop | None = None
        # Open the mic immediately (synchronously) so the device is held and
        # ready before the pipeline starts. This is the single source of truth
        # for the audio stream — no dependency on frame flow. The capture loop
        # (which pushes frames) is deferred until the pipeline activates us.
        import pyaudio
        self._pa = pyaudio.PyAudio()
        self._stream = self._pa.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self._native_rate,
            input=True,
            input_device_index=self._device_index,
            frames_per_buffer=1024,
        )
        log.info(
            "ResamplingAudioInput: opened device %d @ %d Hz → %d Hz",
            self._device_index, self._native_rate, self._target_rate,
        )

    async def _begin_capture(self):
        """Start the capture loop. Idempotent. Must be called from a running
        event loop (we are, because process_frame is awaited by the worker)."""
        if self._task is not None and self._running:
            return
        self._loop = asyncio.get_running_loop()
        self._running = True
        self._task = self._loop.create_task(self._read_loop())
        log.info("ResamplingAudioInput: capture loop started")

    async def stop_capture(self):
        """Stop the capture loop and release the device. Idempotent."""
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None
        if self._stream is not None:
            try:
                self._stream.stop_stream()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None

    # Backwards-compatible alias (main.py calls .stop()).
    stop = stop_capture

    async def _read_loop(self):
        import numpy as np
        chunk_native = 1024  # frames per read at native rate
        try:
            while self._running:
                raw = await self._loop.run_in_executor(
                    None, self._stream.read, chunk_native, False
                )
                # raw is bytes: int16 mono at native_rate
                samples_in = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
                # Linear resample down to target_rate
                n_out = int(len(samples_in) / self._ratio)
                if n_out < 1:
                    continue
                # Fractional-index linear interpolation
                idx = np.arange(n_out) * self._ratio
                idx0 = np.floor(idx).astype(int)
                idx1 = np.minimum(idx0 + 1, len(samples_in) - 1)
                frac = (idx - idx0).astype(np.float32)
                samples_out = samples_in[idx0] * (1.0 - frac) + samples_in[idx1] * frac
                out_bytes = samples_out.astype(np.int16).tobytes()
                # pipecat 1.15.0: InputAudioRawFrame(audio=, sample_rate=,
                # num_channels=). num_frames is computed in __post_init__.
                frame = InputAudioRawFrame(
                    audio=out_bytes,
                    sample_rate=self._target_rate,
                    num_channels=1,
                )
                await self.push_frame(frame)
        except asyncio.CancelledError:
            pass
        except Exception as exc:  # surface capture failures to the pipeline
            log.error("ResamplingAudioInput capture loop error: %s", exc)
            try:
                from pipecat.frames.frames import ErrorFrame
                await self.push_frame(ErrorFrame(error=str(exc)))
            except Exception:
                pass

    async def process_frame(self, frame, direction: FrameDirection):
        """Lifecycle handling + pass-through.

        pipecat 1.15.0 base ``queue_frame`` guarantees the StartFrame is
        dequeued ahead of any buffered frames and routed through
        ``process_frame`` once the processor is set up. So this IS the reliable
        place to start the capture loop: it fires exactly when the pipeline is
        ready, and any audio we push before that is safely buffered by the base
        class until the StartFrame has flowed.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, StartFrame):
            # Forward StartFrame downstream first (every stage must see it),
            # then begin capturing. Audio pushed afterwards flows normally.
            await self.push_frame(frame, direction)
            await self._begin_capture()
        elif isinstance(frame, (EndFrame, CancelFrame)):
            await self.stop_capture()
            await self.push_frame(frame, direction)
        else:
            # Control/system frames: pass through. (Our own audio is pushed
            # directly from _read_loop, never arriving here.)
            await self.push_frame(frame, direction)


# ---------------------------------------------------------------------------
# Pipeline builder
# ---------------------------------------------------------------------------

async def build_pipeline(cfg: Config, **kwargs) -> tuple[Pipeline, KokoroHTTPTTSService]:
    """Build the full-duplex voice assistant pipeline.

    Returns (pipeline, tts_service) so callers can reference TTS for
    interruption/cancellation if needed.

    M1-I (remediated): when ``knowledge_base`` (and ``event_bus``) are
    provided, a VoiceRAGRouter is inserted BETWEEN the STT service and
    the user aggregator. The user aggregator consumes TranscriptionFrames
    (it never forwards them downstream), so the router must sit upstream
    of it to intercept document questions. Document questions are answered
    by the shared KnowledgeBase's grounded QA service; general chat flows
    to the LLM exactly as before.
    """
    log.info("Model server: %s", cfg.server_url)

    # --- 1. Audio transport (mic in → speaker out) ---
    mic_idx = cfg.mic_device
    if mic_idx is None:
        mic_idx = _detect_mic()
    else:
        log.info("Using configured mic device: %d", mic_idx)

    # Determine if the mic needs resampling (some USB mics reject 16 kHz)
    import pyaudio as _pa_mod
    _pa_probe = _pa_mod.PyAudio()
    _dev_info = _pa_probe.get_device_info_by_index(mic_idx)
    _native_rate = int(_dev_info["defaultSampleRate"])
    _needs_resample = (_native_rate != 16000)
    _pa_probe.terminate()

    if _needs_resample:
        # Capture at native rate, resample to 16 kHz in a FrameProcessor
        log.info(
            "Mic device %d native rate %d Hz ≠ 16000 Hz — using resampling input",
            mic_idx, _native_rate,
        )
        transport = LocalAudioTransport(
            params=LocalAudioTransportParams(
                audio_in_enabled=False,  # we handle input ourselves
                audio_out_enabled=True,
                audio_out_sample_rate=24000,
                audio_out_channels=1,
                output_device_index=cfg.speaker_device,
            ),
        )
        audio_input = ResamplingAudioInput(mic_idx, _native_rate, 16000)
    else:
        # Standard path: Pipecat opens the mic directly at 16 kHz
        transport = LocalAudioTransport(
            params=LocalAudioTransportParams(
                audio_in_enabled=True,
                audio_in_sample_rate=16000,
                audio_in_channels=1,
                audio_out_enabled=True,
                audio_out_sample_rate=24000,
                audio_out_channels=1,
                input_device_index=mic_idx,
                output_device_index=cfg.speaker_device,
            ),
        )
        audio_input = None  # transport handles input natively

    # --- 2. VAD (Silero) — passed to user aggregator, NOT a pipeline stage ---
    vad = SileroVADAnalyzer(
        sample_rate=16000,
        params=VADParams(
            confidence=cfg.vad_threshold,
            start_secs=cfg.min_speech_ms / 1000,
            stop_secs=cfg.endpointing_ms / 1000,
            min_volume=0.01,
        ),
    )

    # --- 3. STT (HTTP → Mac /transcribe) ---
    stt = WhisperHTTPSTTService(
        base_url=cfg.server_url,
        sample_rate=16000,
        language="en",
        timeout=30.0,
    )

    # --- 4. LLM (OpenRouter) ---
    llm = OpenRouterLLMService(
        api_key=cfg.openrouter_api_key,
        settings=OpenRouterLLMService.Settings(
            model=cfg.llm_model,
            temperature=cfg.llm_temperature,
            max_tokens=cfg.llm_max_tokens,
        ),
    )

    # --- 5. TTS (HTTP → Mac /speak) ---
    tts = KokoroHTTPTTSService(
        base_url=cfg.server_url,
        sample_rate=24000,
        voice=cfg.tts_voice,
        timeout=30.0,
    )

    # --- 6. LLM Context with system prompt ---
    # M1-A: no tools (MCP integration arrives in M2)
    system_prompt = build_system_prompt(cfg)
    lmc = LLMContext(
        messages=[
            {"role": "system", "content": system_prompt},
        ],
        tools=[],
    )

    # --- 7. Aggregator pair (VAD drives user turn detection) ---
    pair = LLMContextAggregatorPair(
        lmc,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=vad,
            empty_user_turn=EmptyUserTurnConfig(
                interrupted_prompt=None,
                idle_prompt=None,
            ),
        ),
        assistant_params=LLMAssistantAggregatorParams(),
    )

    # --- 8. Assemble pipeline ---
    # M1-I (remediated): the VoiceRAGRouter sits UPSTREAM of the user
    # aggregator. The aggregator CONSUMES TranscriptionFrames (it never
    # pushes them downstream), so a router placed after it would never
    # see a transcription. Upstream, the router intercepts document
    # questions before aggregation and forwards everything else.
    kb = kwargs.get("knowledge_base")
    bus = kwargs.get("event_bus")
    rag_router: FrameProcessor | None = None
    if kb is not None and bus is not None:
        from app.voice.rag_router import VoiceRAGRouter

        rag_router = VoiceRAGRouter(kb, bus, lmc)
        rag_router.attach_user_aggregator(pair.user())
        # Grounded answers are delivered straight to TTS: the user aggregator
        # (between the router and TTS) consumes bot-response frames and would
        # swallow them, and routing through the LLM would trigger the
        # conversational model on a document turn.
        rag_router.attach_downstream(tts)
        log.info("  VoiceRAGRouter inserted upstream of user aggregator "
                 "(shared KnowledgeBase, %d chunks)",
                 await kb.chunk_count())

    stages: list[FrameProcessor] = [
        (audio_input if audio_input else transport.input()),
        stt,
    ]
    if rag_router is not None:
        stages.append(rag_router)
    stages.extend([
        pair.user(),
        llm,
        tts,
        transport.output(),
    ])
    # Optional dashboard observer (M1-D: terminal dashboard)
    dashboard_observer: FrameProcessor | None = kwargs.get("dashboard_observer")
    if dashboard_observer is not None:
        stages.append(dashboard_observer)
    stages.append(pair.assistant())

    pipeline = Pipeline(stages)

    # Attach resampling input lifecycle to the pipeline so it starts/stops
    # with the pipeline worker.
    if audio_input is not None:
        pipeline._audio_input = audio_input  # type: ignore[attr-defined]

    return pipeline, tts


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

async def run_pipeline(cfg: Config) -> None:
    """Build and run the Beshie Pipecat pipeline. Blocks until Ctrl+C."""

    pipeline, tts = await build_pipeline(cfg)

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=16000,
            audio_out_sample_rate=24000,
        ),
        idle_timeout_secs=60,
    )

    runner = WorkerRunner(handle_sigint=True)

    log.info("Beshie pipeline starting…")
    log.info("  ASR: %s (Mac %s)", cfg.asr_model, cfg.server_url)
    log.info("  TTS: Kokoro (voice=%s)", cfg.tts_voice)
    log.info("  LLM: %s (%s)", cfg.llm_model, cfg.llm_gateway)
    log.info("  VAD: threshold=%.2f min_speech=%dms endpointing=%dms",
             cfg.vad_threshold, cfg.min_speech_ms, cfg.endpointing_ms)
    log.info("  MCP: %s (stubbed in M1-A, active in M2)", cfg.mcp_url)

    await runner.add_workers(worker)
    await runner.run()

    # Cleanup
    await tts.close()
    log.info("Beshie pipeline cleaned up")


def main() -> None:
    """CLI entry point: python -m app.main"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = Config.load()

    problems = cfg.validate()
    for p in problems:
        log.warning("CONFIG: %s", p)
    if not cfg.openrouter_api_key:
        log.error(
            "OPENROUTER_API_KEY is empty. Add it to .env or set the "
            "OPENROUTER_API_KEY environment variable."
        )
        sys.exit(1)

    log.info("Beshie v0.1.0 (M1-A) — voice foundation")
    log.info("  Assistant: %s", cfg.assistant_name)
    log.info("  Model server: %s", cfg.server_url)
    log.info("  MCP: %s (inactive until M2)", cfg.mcp_url)
    log.info("  Say something to begin the conversation.")

    asyncio.run(run_pipeline(cfg))


if __name__ == "__main__":
    main()
