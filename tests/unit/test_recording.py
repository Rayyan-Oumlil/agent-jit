from dataclasses import replace
from pathlib import Path

import pytest

from agent_jit.ir import ToolRejected, Trace
from agent_jit.store import TraceStore
from agent_jit.tools import LLMClient, ToolRegistry
from agent_jit.tracer import RecordingLLM, RecordingTools


async def test_steps_and_tokens_are_recorded(registry: ToolRegistry, llm: LLMClient) -> None:
    tools, rec = RecordingTools(registry), RecordingLLM(llm)
    await tools.call("get_order", {"order_id": "8821"})
    await rec.complete([], [])
    assert tools.steps[0].tool == "get_order" and tools.steps[0].ok
    assert tools.steps[0].effect == "read"
    assert (rec.calls, rec.tokens) == (1, 10)


async def test_rejected_call_is_recorded_as_not_ok_and_reraised(registry: ToolRegistry) -> None:
    tools = RecordingTools(registry)
    with pytest.raises(ToolRejected):
        await tools.call("refuse", {})
    assert tools.steps[0].ok is False


async def test_recorded_result_is_a_copy(registry: ToolRegistry) -> None:
    tools = RecordingTools(registry)
    returned = await tools.call("get_order", {"order_id": "1"})
    returned["status"] = "mutated"
    assert tools.steps[0].result["status"] == "delivered"


def test_store_round_trips_only_successful(tmp_path: Path, trace: Trace) -> None:
    store = TraceStore(tmp_path / "t.sqlite")
    store.save(trace)
    store.save(replace(trace, run_id="b", success=False))
    store.save(replace(trace, run_id="c", success=None))
    assert store.successful() == (trace,)


def test_non_json_result_raises(tmp_path: Path, trace_with_object_result: Trace) -> None:
    with pytest.raises(TypeError):
        TraceStore(tmp_path / "t.sqlite").save(trace_with_object_result)
