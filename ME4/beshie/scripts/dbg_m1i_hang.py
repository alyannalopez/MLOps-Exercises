"""Bounded debug: drive the real harness with DEBUG logging to find the hang."""
import asyncio
import logging
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, ".")
sys.path.insert(0, "tests")

logging.basicConfig(level=logging.DEBUG, format="%(levelname)-7s %(name)s: %(message)s")
for noisy in ("asyncio", "urllib3", "httpx", "httpcore", "chromadb"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

from app.config import Config
from app.events import EventBus
from app.rag.knowledge import KnowledgeBase
from test_m1i_pipeline_integration import DOC_QUESTION, StubLLM, VoicePipelineHarness, CORPUS


async def main():
    tmp = Path(tempfile.mkdtemp())
    cfg = Config(
        openrouter_api_key="test-key",
        llm_model="stub/model",
        store_backend="memory",
        kb_persist_dir=str(tmp / "chroma"),
        kb_collection="m1i_pipe_dbg",
        embedding_provider="onnx",
        qa_min_score=0.10,
        assistant_name="Beshie",
    )
    bus = EventBus()
    kb = KnowledgeBase(cfg, bus, llm=StubLLM())
    await kb.ingest_path(CORPUS / "aurora_revenue.pdf")

    harness = VoicePipelineHarness(kb, kb.bus)
    print(">>> starting harness", flush=True)
    await harness.start()
    print(">>> harness started", flush=True)
    print(">>> feeding transcription", flush=True)
    await harness.feed_transcription(DOC_QUESTION)
    print(">>> fed; waiting for QA call", flush=True)
    ok = await harness.wait_for(lambda: bool(kb.qa._llm.calls), timeout=15.0)
    print(f">>> qa called: {ok}", flush=True)
    ok2 = await harness.wait_for(lambda: harness.tts.llm_ends >= 1, timeout=15.0)
    print(f">>> tts end: {ok2}", flush=True)
    print(">>> stopping", flush=True)
    await harness.stop()
    print(">>> stopped cleanly", flush=True)
    await bus.shutdown()


asyncio.run(asyncio.wait_for(main(), timeout=60))
