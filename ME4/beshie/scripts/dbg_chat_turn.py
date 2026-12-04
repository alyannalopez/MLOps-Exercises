"""Debug: run the conversational-turn pipeline harness manually."""
import asyncio
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tests.test_m1i_pipeline_integration import (  # noqa: E402
    CHAT_QUESTION,
    CHAT_REPLY,
    VoicePipelineHarness,
    _cfg,
)
from app.events import EventBus  # noqa: E402
from app.rag.knowledge import KnowledgeBase  # noqa: E402
from tests.test_m1i_pipeline_integration import StubLLM  # noqa: E402

HERE = Path(__file__).resolve().parent.parent / "tests"
CORPUS = HERE / "m1g_corpus"


def _dump_stop_state(ua) -> None:
    ss = ua._params.user_turn_strategies
    print(f"  start strategies={[type(s).__name__ for s in (ss.start or [])]}", flush=True)
    print(f"  stop strategies={[type(s).__name__ for s in (ss.stop or [])]}", flush=True)
    strat = (ss.stop or [None])[0]
    if strat is not None:
        print(
            f"  stop strategy: _turn_open={strat._turn_open} _text={strat._text!r} "
            f"_user_speaking={strat._user_speaking} _decided={strat._decided} "
            f"_turn_announced_elsewhere={strat._turn_announced_elsewhere}",
            flush=True,
        )
    ctrl = ua._user_turn_controller
    act = ctrl.user_turn_strategies
    a = (act.stop or [None])[0]
    print(f"ACTIVE stop strategy object: {id(a)} vs params object: {id((ss.stop or [None])[0])}", flush=True)
    if a is not None:
        print(
            f"ACTIVE stop: _turn_open={getattr(a, '_turn_open', 'n/a')} "
            f"_text={getattr(a, '_text', 'n/a')!r} _user_speaking={getattr(a, '_user_speaking', 'n/a')} "
            f"_decided={getattr(a, '_decided', 'n/a')} _turn_announced_elsewhere={getattr(a, '_turn_announced_elsewhere', 'n/a')} "
            f"handlers={list(a._event_handlers.keys()) if hasattr(a, '_event_handlers') else 'n/a'}",
            flush=True,
        )


async def main() -> None:
    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="m1i_dbg_"))
    cfg = _cfg(tmp)
    bus = EventBus()
    kb = KnowledgeBase(cfg, bus, llm=StubLLM())
    await kb.ingest_path(CORPUS / "aurora_revenue.pdf")
    print("ingested", flush=True)

    harness = VoicePipelineHarness(kb, kb.bus)
    ua = harness.pair.user()
    import time

    strat = (ua._params.user_turn_strategies.stop or [None])[0]
    orig_handle_started = strat.handle_user_turn_started
    orig_process_frame = strat.process_frame

    async def traced_handle_started():
        print(f"  [trace] handle_user_turn_started called at {time.time()}", flush=True)
        await orig_handle_started()

    async def traced_process_frame(frame):
        print(f"  [trace] stop strategy process_frame({type(frame).__name__})", flush=True)
        r = await orig_process_frame(frame)
        print(
            f"  [trace] after process_frame({type(frame).__name__}): "
            f"_turn_open={strat._turn_open} _text={strat._text!r} _user_speaking={strat._user_speaking} "
            f"_decided={strat._decided} _turn_announced_elsewhere={strat._turn_announced_elsewhere}",
            flush=True,
        )
        return r

    strat.handle_user_turn_started = traced_handle_started
    strat.process_frame = traced_process_frame
    print("stop strategy BEFORE start:", flush=True)
    _dump_stop_state(ua)
    await harness.start()
    print("stop strategy AFTER start:", flush=True)
    _dump_stop_state(ua)
    print("pipeline started", flush=True)

    # Reproduce feed_transcription with finalized=True
    import time as _time
    from pipecat.frames.frames import (
        TranscriptionFrame,
        VADUserStartedSpeakingFrame,
        VADUserStoppedSpeakingFrame,
    )

    print("feeding transcription (finalized=True)...", flush=True)
    from pipecat.frames.frames import UserStoppedSpeakingFrame as _USS

    await harness.worker.queue_frame(VADUserStartedSpeakingFrame())
    await harness.worker.queue_frame(
        TranscriptionFrame(
            text=CHAT_QUESTION, user_id="user", timestamp="", language="en", finalized=True
        )
    )
    # Stop signal AFTER the transcript: the external stop strategy gates
    # its decision on _user_speaking, which the stop signal clears.
    await harness.worker.queue_frame(_USS())
    print("fed; waiting for LLM context...", flush=True)

    ok = await harness.wait_for(lambda: harness.llm.seen_contexts, timeout=15.0)
    print(f"llm saw context: {ok}; contexts={harness.llm.seen_contexts}", flush=True)

    ok = await harness.wait_for(lambda: harness.tts.llm_ends >= 1, timeout=15.0)
    print(f"tts got response: {ok}; texts={harness.tts.llm_texts}", flush=True)

    # Dump aggregator internals for diagnosis.
    ua = harness.pair.user()
    print(f"ua._aggregation={ua._aggregation!r}", flush=True)
    print(f"ua._realtime_service_mode={ua._realtime_service_mode!r}", flush=True)
    print(f"ua._user_is_muted={getattr(ua, '_user_is_muted', 'n/a')!r}", flush=True)
    ctrl = ua._user_turn_controller
    print(f"controller={ctrl!r}", flush=True)
    print(f"controller._user_turn={getattr(ctrl, '_user_turn', 'n/a')!r}", flush=True)
    print(f"controller._user_speaking={getattr(ctrl, '_user_speaking', 'n/a')!r}", flush=True)
    print(f"controller._user_turn_stop_decisions={getattr(ctrl, '_user_turn_stop_decisions', 'n/a')!r}", flush=True)
    ss = ua._params.user_turn_strategies
    print(f"start strategies={[type(s).__name__ for s in (ss.start or [])]}", flush=True)
    print(f"stop strategies={[type(s).__name__ for s in (ss.stop or [])]}", flush=True)
    strat = (ss.stop or [None])[0]
    if strat is not None:
        print(f"stop strategy: _turn_open={strat._turn_open} _text={strat._text!r} _user_speaking={strat._user_speaking} _decided={strat._decided} _turn_announced_elsewhere={strat._turn_announced_elsewhere}", flush=True)
    print(f"lmc.messages={[ (m['role'], m['content'][:60]) for m in harness.lmc.messages ]}", flush=True)

    try:
        await asyncio.wait_for(harness.stop(), timeout=15.0)
        print("stopped cleanly", flush=True)
    except Exception:
        traceback.print_exc()
        print("stop FAILED", flush=True)
    await bus.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
