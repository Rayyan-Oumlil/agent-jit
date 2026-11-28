import asyncio
import tempfile
from collections import Counter
from collections.abc import Awaitable, Callable
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from agent_jit.journal import Journal, JournaledTools
from agent_jit.tools import ToolRegistry

Call = tuple[str, str]
CALLS = st.lists(
    st.tuples(st.sampled_from(["refund", "send_email"]), st.sampled_from(["1", "2", "3"])),
    max_size=12,
)


def _make(name: str, executed: Counter[Call]) -> Callable[[str], Awaitable[dict[str, str]]]:
    async def fn(order_id: str) -> dict[str, str]:
        executed[(name, order_id)] += 1
        return {"status": "ok"}

    return fn


async def scenario(before: list[Call], during: list[Call]) -> None:
    executed: Counter[Call] = Counter()
    reg = ToolRegistry()
    for name in ("refund", "send_email"):
        reg.register(name, _make(name, executed), {})
    with tempfile.TemporaryDirectory() as d:
        tools = JournaledTools(reg, Journal(Path(d) / "j.sqlite"), "run")
        for tool, order in before:
            await tools.call(tool, {"order_id": order})
        done_before = set(before)
        counts_before = Counter(executed)
        tools.start_replay()
        for tool, order in during:
            await tools.call(tool, {"order_id": order})
        for pair in set(during) | done_before:
            extra = executed[pair] - counts_before[pair]
            if pair in done_before:
                assert extra == 0, f"{pair} executed again during replay"
            assert extra <= 1, f"{pair} executed more than once during replay"


@settings(max_examples=60, deadline=None)
@given(before=CALLS, during=CALLS)
def test_no_call_done_before_replay_executes_again_during_replay(
    before: list[Call], during: list[Call]
) -> None:
    asyncio.run(scenario(before, during))
