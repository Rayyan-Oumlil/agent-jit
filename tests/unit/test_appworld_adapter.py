"""The AppWorld tool adapter, tested against a fake world (no appworld install needed)."""

import pytest

from agent_jit.adapters.appworld import AppWorldTools, classify_effect, specs_from_docs
from agent_jit.ir import ToolRejected

DOCS = [
    {
        "type": "function",
        "function": {
            "name": "spotify__show_account",
            "description": "Show your account information.",
            "parameters": {
                "type": "object",
                "properties": {"access_token": {"type": "string"}},
            },
        },
        "canary_string": "appworld:xyz",
    },
    {
        "type": "function",
        "function": {
            "name": "spotify__like_song",
            "description": "Like a song.",
            "parameters": {"type": "object", "properties": {"song_id": {"type": "integer"}}},
        },
    },
]


class FakeWorld:
    def __init__(self, output: str) -> None:
        self.output = output
        self.code: list[str] = []

    def execute(self, code: str) -> str:
        self.code.append(code)
        return self.output


@pytest.mark.parametrize(
    ("name", "effect"),
    [
        ("spotify__show_account", "read"),
        ("venmo__search_users", "read"),
        ("spotify__login", "read"),
        ("spotify__like_song", "write"),
        ("venmo__create_transaction", "write"),
        ("supervisor__complete_task", "write"),
        ("mystery", "write"),
    ],
)
def test_classify_effect(name: str, effect: str) -> None:
    assert classify_effect(name) == effect


def test_specs_from_docs_keep_description_and_drop_canary() -> None:
    first, second = specs_from_docs(DOCS)
    assert first.name == "spotify__show_account"
    assert first.effect == "read"
    assert first.schema["description"] == "Show your account information."
    assert first.schema["properties"] == {"access_token": {"type": "string"}}
    assert "canary_string" not in first.schema
    assert second.effect == "write"


async def test_call_runs_code_and_parses_python_repr_output() -> None:
    world = FakeWorld("{'a': 1, 'b': [True, None]}")
    tools = AppWorldTools(world, DOCS)
    result = await tools.call("spotify__show_account", {"access_token": "t"})
    assert result == {"a": 1, "b": [True, None]}
    assert world.code == ["print(apis.spotify.show_account(**{'access_token': 't'}))"]


async def test_call_parses_json_and_lists() -> None:
    assert await AppWorldTools(FakeWorld('{"x": 2}'), DOCS).call("spotify__show_account", {}) == {
        "x": 2
    }
    assert await AppWorldTools(FakeWorld("[1, 2]"), DOCS).call("spotify__show_account", {}) == [
        1,
        2,
    ]


async def test_failed_execution_raises_tool_rejected_with_last_line() -> None:
    out = "Execution failed. Traceback:\n  File x\nException: Response status code is 401"
    with pytest.raises(ToolRejected, match="401"):
        await AppWorldTools(FakeWorld(out), DOCS).call("spotify__show_account", {})


async def test_unknown_tool_is_rejected_before_anything_runs() -> None:
    world = FakeWorld("{}")
    with pytest.raises(KeyError):
        await AppWorldTools(world, DOCS).call("spotify__nope", {})
    assert world.code == []


async def test_unparseable_output_is_returned_as_text() -> None:
    result = await AppWorldTools(FakeWorld("just words"), DOCS).call("spotify__show_account", {})
    assert result == "just words"


def test_spec_lookup_and_listing() -> None:
    tools = AppWorldTools(FakeWorld("{}"), DOCS)
    assert [s.name for s in tools.specs()] == ["spotify__show_account", "spotify__like_song"]
    assert tools.spec("spotify__like_song").effect == "write"
    with pytest.raises(KeyError):
        tools.spec("missing")


class Evil:
    def __repr__(self) -> str:
        return "__import__('os').system('boom')"


async def test_non_json_arguments_are_rejected_before_anything_runs() -> None:
    world = FakeWorld("{}")
    with pytest.raises(ToolRejected, match="JSON"):
        await AppWorldTools(world, DOCS).call("spotify__show_account", {"access_token": Evil()})
    assert world.code == []


async def test_deeply_nested_output_is_returned_as_text_not_a_crash() -> None:
    nested = "[" * 5000 + "]" * 5000
    result = await AppWorldTools(FakeWorld(nested), DOCS).call("spotify__show_account", {})
    assert isinstance(result, str)


async def test_output_nested_deeper_than_the_limit_is_text_on_every_python_version() -> None:
    nested = "[" * 200 + "]" * 200  # parses fine on every version, but is no tool result
    result = await AppWorldTools(FakeWorld(nested), DOCS).call("spotify__show_account", {})
    assert isinstance(result, str)
