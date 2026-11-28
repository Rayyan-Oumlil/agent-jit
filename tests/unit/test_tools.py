import pytest

from agent_jit.tools import ToolRegistry


async def noop(**_: object) -> dict[str, object]:
    return {}


async def test_unannotated_tool_is_write() -> None:
    reg = ToolRegistry()
    reg.register("t", noop, {})
    assert reg.spec("t").effect == "write"


async def test_unknown_and_duplicate_tools_raise() -> None:
    reg = ToolRegistry()
    with pytest.raises(KeyError):
        await reg.call("missing", {})
    reg.register("t", noop, {})
    with pytest.raises(ValueError):
        reg.register("t", noop, {})
