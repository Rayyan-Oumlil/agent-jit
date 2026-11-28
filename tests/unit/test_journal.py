import asyncio
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from agent_jit.ir import OutcomeUnknown, ToolRejected
from agent_jit.journal import Journal, JournaledTools
from agent_jit.tools import ToolRegistry


class Harness:
    def __init__(self, tmp_path: Path) -> None:
        self.counter: Counter[str] = Counter()
        self.keys: list[Any] = []
        self.registry = ToolRegistry()
        reg = self.registry

        async def refund(order_id: str) -> dict[str, str]:
            self.counter["refund"] += 1
            return {"status": "ok"}

        async def flaky_write() -> None:
            self.counter["flaky_write"] += 1
            raise TimeoutError("socket timed out")

        async def cancelled_write() -> None:
            self.counter["cancelled_write"] += 1
            raise asyncio.CancelledError

        async def picky_write() -> dict[str, str]:
            self.counter["picky_write"] += 1
            if self.counter["picky_write"] == 1:
                raise ToolRejected("not now")
            return {"status": "ok"}

        async def idem_write(request_key: str) -> dict[str, str]:
            self.counter["idem_write"] += 1
            self.keys.append(request_key)
            if self.counter["idem_write"] == 1:
                raise TimeoutError("lost the response")
            return {"status": "ok"}

        async def always_fail(request_key: str) -> None:
            self.counter["always_fail"] += 1
            raise TimeoutError("never answers")

        async def weird_write() -> object:
            self.counter["weird_write"] += 1
            return object()

        async def get_order(order_id: str) -> dict[str, str]:
            self.counter["get_order"] += 1
            return {"id": order_id}

        reg.register("refund", refund, {})
        reg.register("flaky_write", flaky_write, {})
        reg.register("cancelled_write", cancelled_write, {})
        reg.register("picky_write", picky_write, {})
        reg.register("idem_write", idem_write, {}, idempotency_param="request_key")
        reg.register("always_fail", always_fail, {}, idempotency_param="request_key")
        reg.register("weird_write", weird_write, {})
        reg.register("get_order", get_order, {}, effect="read")
        self.journal = Journal(tmp_path / "j.sqlite")
        self.tools = JournaledTools(reg, self.journal, "run-1")


@pytest.fixture
def h(tmp_path: Path) -> Harness:
    return Harness(tmp_path)


async def test_replay_returns_stored_result_without_executing(h: Harness) -> None:
    await h.tools.call("refund", {"order_id": "1"})
    h.tools.start_replay()
    assert await h.tools.call("refund", {"order_id": "1"}) == {"status": "ok"}
    assert h.counter["refund"] == 1


async def test_identical_calls_outside_replay_both_execute(h: Harness) -> None:
    await h.tools.call("refund", {"order_id": "1"})
    await h.tools.call("refund", {"order_id": "1"})
    assert h.counter["refund"] == 2


async def test_replay_with_different_arguments_executes(h: Harness) -> None:
    await h.tools.call("refund", {"order_id": "1"})
    h.tools.start_replay()
    await h.tools.call("refund", {"order_id": "2"})
    assert h.counter["refund"] == 2


async def test_repeat_during_replay_is_also_answered_from_the_journal(h: Harness) -> None:
    h.tools.start_replay()
    await h.tools.call("refund", {"order_id": "1"})
    await h.tools.call("refund", {"order_id": "1"})
    assert h.counter["refund"] == 1


async def test_reads_pass_through_and_are_not_journaled(h: Harness) -> None:
    await h.tools.call("get_order", {"order_id": "1"})
    h.tools.start_replay()
    await h.tools.call("get_order", {"order_id": "1"})
    assert h.counter["get_order"] == 2
    assert h.journal.status("run-1", "get_order", {"order_id": "1"}) is None


async def test_timeout_is_unknown_and_blocks_all_further_writes(h: Harness) -> None:
    with pytest.raises(OutcomeUnknown):
        await h.tools.call("flaky_write", {})
    with pytest.raises(OutcomeUnknown):
        await h.tools.call("flaky_write", {})
    with pytest.raises(OutcomeUnknown):
        await h.tools.call("refund", {"order_id": "1"})
    assert h.counter == Counter({"flaky_write": 1})
    assert h.journal.status("run-1", "flaky_write", {}) == "unknown"


async def test_reads_still_work_after_an_unknown_write(h: Harness) -> None:
    with pytest.raises(OutcomeUnknown):
        await h.tools.call("flaky_write", {})
    assert await h.tools.call("get_order", {"order_id": "1"}) == {"id": "1"}


async def test_cancelled_write_is_unknown_and_cancellation_propagates(h: Harness) -> None:
    with pytest.raises(asyncio.CancelledError):
        await h.tools.call("cancelled_write", {})
    assert h.journal.status("run-1", "cancelled_write", {}) == "unknown"
    with pytest.raises(OutcomeUnknown):
        await h.tools.call("refund", {"order_id": "1"})
    assert h.counter["refund"] == 0


async def test_rejected_write_may_be_retried(h: Harness) -> None:
    with pytest.raises(ToolRejected):
        await h.tools.call("picky_write", {})
    assert h.journal.status("run-1", "picky_write", {}) == "failed"
    assert await h.tools.call("picky_write", {}) == {"status": "ok"}
    assert h.counter["picky_write"] == 2
    assert h.journal.status("run-1", "picky_write", {}) == "done"


async def test_idempotent_tool_retries_once_with_the_same_key(h: Harness) -> None:
    assert await h.tools.call("idem_write", {}) == {"status": "ok"}
    assert h.counter["idem_write"] == 2
    assert len(h.keys) == 2 and h.keys[0] == h.keys[1]
    assert h.keys[0].startswith("run-1:")
    assert h.journal.status("run-1", "idem_write", {}) == "done"


async def test_idempotent_tool_failing_twice_is_unknown(h: Harness) -> None:
    with pytest.raises(OutcomeUnknown):
        await h.tools.call("always_fail", {})
    assert h.counter["always_fail"] == 2
    assert h.journal.status("run-1", "always_fail", {}) == "unknown"


async def test_leftover_pending_row_blocks_writes(h: Harness) -> None:
    h.journal.begin("run-1", "refund", {"order_id": "9"})  # a crashed process left this behind
    with pytest.raises(OutcomeUnknown):
        await h.tools.call("refund", {"order_id": "1"})
    assert h.counter["refund"] == 0


async def test_other_runs_are_not_blocked(h: Harness) -> None:
    with pytest.raises(OutcomeUnknown):
        await h.tools.call("flaky_write", {})
    other = JournaledTools(h.registry, h.journal, "run-2")
    await other.call("refund", {"order_id": "1"})
    assert h.counter["refund"] == 1


async def test_non_json_result_is_returned_but_never_replayed(h: Harness) -> None:
    await h.tools.call("weird_write", {})
    h.tools.start_replay()
    with pytest.raises(OutcomeUnknown):
        await h.tools.call("weird_write", {})
    assert h.counter["weird_write"] == 1


async def test_non_json_arguments_fail_before_anything_runs(h: Harness) -> None:
    with pytest.raises(TypeError):
        await h.tools.call("refund", {"order_id": object()})
    assert h.counter["refund"] == 0


async def test_unknown_tool_raises_key_error(h: Harness) -> None:
    with pytest.raises(KeyError):
        await h.tools.call("missing", {})


async def test_concurrent_writes_in_one_run_are_serialized(h: Harness) -> None:
    results = await asyncio.gather(
        h.tools.call("refund", {"order_id": "1"}), h.tools.call("refund", {"order_id": "2"})
    )
    assert list(results) == [{"status": "ok"}, {"status": "ok"}]
    assert h.counter["refund"] == 2


async def test_rejection_on_retry_after_an_unknown_attempt_stays_unknown(tmp_path: Path) -> None:
    calls = 0

    async def timeout_then_duplicate(request_key: str) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise TimeoutError("lost the response")
        raise ToolRejected("duplicate request key")

    reg = ToolRegistry()
    reg.register("pay", timeout_then_duplicate, {}, idempotency_param="request_key")
    journal = Journal(tmp_path / "j.sqlite")
    tools = JournaledTools(reg, journal, "run-1")
    with pytest.raises(OutcomeUnknown):
        await tools.call("pay", {})
    assert journal.status("run-1", "pay", {}) == "unknown"
    with pytest.raises(OutcomeUnknown):
        await tools.call("pay", {})
    assert calls == 2
