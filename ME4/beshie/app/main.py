"""Beshie — full-duplex multimodal RAG voice agent.

Entry point: python -m app.main

M1-A: Voice pipeline (Pipecat + Silero VAD + Whisper ASR + Kokoro TTS)
M1-B: Mac model server integration
M1-C: EventBus + typed events
M1-D: WebSocket + terminal interface
M1-E: Application integration (EventBus wired to pipeline + interfaces)
"""
from __future__ import annotations

import asyncio
import logging
import sys

# Configure logging before importing any application modules or Pipecat
# services, so that all diagnostic output goes to logs/beshie.log instead
# of cluttering the conversational terminal.
from app.logging_config import configure_logging

configure_logging()

# Only import application modules after logging is configured.
from app.config import Config
from app.application import Application
from app.voice.pipeline import build_pipeline, WorkerRunner, PipelineWorker, PipelineParams

log = logging.getLogger("beshie")


async def run_application(cfg: Config) -> None:
    """Build and run the full Beshie application with all interfaces."""

    # 1. Create and start the application (EventBus + terminal + WS)
    app = Application(cfg)
    await app.start()

    # 2. Build the voice pipeline with the EventPublisher as observer
    #    The EventPublisher is inserted as the dashboard_observer kwarg,
    #    which places it after the output transport in the pipeline.
    #    It passes all frames through unchanged and publishes events.
    #    M1-I: the shared KnowledgeBase + EventBus are passed so the
    #    VoiceRAGRouter can answer document questions in-voice.
    pipeline, tts = await build_pipeline(
        cfg,
        dashboard_observer=app.publisher_frame_processor,
        knowledge_base=app.kb,
        event_bus=app.bus,
    )
    log.info("  EventPublisher wired into pipeline (observing all frames)")

    # 3. Create and run the pipeline worker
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
    log.info("  WS:  ws://%s:%d/ws", cfg.ws_host, cfg.ws_port)
    log.info("  Say something to begin the conversation.")

    await runner.add_workers(worker)
    try:
        await runner.run()
    finally:
        # 4. Cleanup
        await tts.close()
        await app.stop()
        log.info("Beshie application cleaned up")


async def run_rag_session(cfg: Config) -> None:
    """Run the document Q&A session (M1-H).

    Builds the application (EventBus + terminal + WebSocket + knowledge
    base) WITHOUT the voice pipeline, then hands control to the terminal
    RAG command loop. Ingestion progress, answers, and citations are
    published to the EventBus and rendered by the terminal and forwarded
    to any connected WebSocket client.
    """
    from app.interfaces.terminal import TerminalInterface

    app = Application(cfg, enable_ws=True, enable_terminal=False)
    await app.start()
    assert app.kb is not None, "knowledge base not initialised"

    # A dedicated terminal renderer (the app's own terminal is disabled so
    # this loop owns stdout cleanly). It subscribes to the same bus, so
    # ingestion/answer/citation events render live.
    term = TerminalInterface(app.bus)
    term.start()

    log.info("Beshie document Q&A ready (store=%s, %d chunks)",
             app.kb.store_kind, await app.kb.chunk_count())
    try:
        await term.run_rag_session(app.kb)
    finally:
        await term.shutdown()
        await app.stop()
        log.info("Beshie document Q&A session ended")


def main() -> None:
    """CLI entry point: python -m app.main [--rag]"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    # Keep the terminal focused on the conversation. Third-party libraries
    # (pipecat, httpx, uvicorn, starlette, asyncio) are noisy at INFO/DEBUG;
    # raise them to WARNING so only `beshie.*` INFO + the rendered dialogue
    # reach stdout. beshie's own loggers stay at INFO.
    for _noisy in ("pipecat", "httpx", "uvicorn", "starlette", "asyncio",
                   "multipart", "charset_normalizer", "urllib3"):
        logging.getLogger(_noisy).setLevel(logging.WARNING)

    rag_mode = "--rag" in sys.argv
    verbose = "-v" in sys.argv or "--verbose" in sys.argv
    if not verbose:
        # Demote beshie's own INFO status chatter to WARNING so the terminal
        # shows only the rendered dialogue (You:/Beshie:) plus real errors.
        # Re-enable full logging with: python -m app.main -v
        for _name, _lvl in logging.root.manager.loggerDict.items():
            if _name == "beshie" or _name.startswith("beshie."):
                logging.getLogger(_name).setLevel(logging.WARNING)

    cfg = Config.load()

    problems = cfg.validate()
    for p in problems:
        log.warning("CONFIG: %s", p)
    if not cfg.openrouter_api_key and (cfg.llm_provider or "openrouter") == "openrouter":
        log.error(
            "OPENROUTER_API_KEY is empty. Add it to .env or set the "
            "OPENROUTER_API_KEY environment variable. (Or configure a "
            "different provider via BESHIE_LLM_PROVIDER + BESHIE_LLM_BASE_URL.)"
        )
        sys.exit(1)

    log.info("Beshie v0.2.0 (M1-E) — integrated application")
    log.info("  Assistant: %s", cfg.assistant_name)
    log.info("  Model server: %s", cfg.server_url)
    log.info("  WebSocket: ws://%s:%d/ws", cfg.ws_host, cfg.ws_port)
    log.info("  Store: %s | Embeddings: %s", cfg.store_backend, cfg.embedding_provider)

    if rag_mode:
        asyncio.run(run_rag_session(cfg))
    else:
        asyncio.run(run_application(cfg))


if __name__ == "__main__":
    main()
