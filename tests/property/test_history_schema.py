from typing import Any

from hypothesis import given
from hypothesis import strategies as st

from agent_jit.ir import TraceStep
from agent_jit.runtime import synthetic_history

JSON = st.recursive(
    st.one_of(st.none(), st.booleans(), st.integers(), st.text(max_size=6)),
    lambda inner: st.one_of(
        st.lists(inner, max_size=3), st.dictionaries(st.text(max_size=4), inner, max_size=3)
    ),
    max_leaves=6,
)
STEPS = st.lists(
    st.builds(
        lambda tool, args, result, ok: (tool, args, result, ok),
        st.sampled_from(["get_order", "refund_order", "send_email"]),
        st.dictionaries(st.text(min_size=1, max_size=4), JSON, max_size=3),
        JSON,
        st.booleans(),
    ),
    max_size=6,
)


@given(raw=STEPS, request=st.text(max_size=10))
def test_synthetic_history_pairs_every_tool_call_with_exactly_one_result(
    raw: list[tuple[str, dict[str, Any], Any, bool]], request: str
) -> None:
    steps = tuple(TraceStep(i, t, a, r, "write", ok) for i, (t, a, r, ok) in enumerate(raw))
    messages = synthetic_history(request, steps)
    assert messages[0].role == "user" and messages[0].content == request
    assert len(messages) == 1 + 2 * len(steps)
    ids = []
    for assistant, tool in zip(messages[1::2], messages[2::2], strict=True):
        assert assistant.role == "assistant" and len(assistant.tool_calls) == 1
        assert tool.role == "tool" and tool.tool_call_id == assistant.tool_calls[0].id
        ids.append(tool.tool_call_id)
    assert len(set(ids)) == len(ids)
