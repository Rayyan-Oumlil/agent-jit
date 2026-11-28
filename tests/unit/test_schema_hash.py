import dataclasses
import json
import sqlite3
from pathlib import Path

from agent_jit.compiler import compile_skill, load_skill, skill_is_current
from agent_jit.ir import Trace
from agent_jit.store import TraceStore
from agent_jit.tools import ToolSpec, schema_hash
from tests.conftest import make_trace


def refund_specs() -> list[ToolSpec]:
    return [
        ToolSpec("get_order", {"type": "object"}, "read"),
        ToolSpec("refund_order", {"type": "object"}, "write"),
    ]


def test_hash_changes_with_schema_effect_idempotency_and_name_but_not_key_order() -> None:
    base = ToolSpec("t", {"a": 1, "b": 2}, "read")
    assert schema_hash(base) == schema_hash(ToolSpec("t", {"b": 2, "a": 1}, "read"))
    assert len(schema_hash(base)) == 16
    variants = [
        ToolSpec("t", {"a": 1}, "read"),
        ToolSpec("t", {"a": 1, "b": 2}, "write"),
        ToolSpec("t", {"a": 1, "b": 2}, "read", idempotency_param="k"),
        ToolSpec("u", {"a": 1, "b": 2}, "read"),
    ]
    assert len({schema_hash(base), *(schema_hash(v) for v in variants)}) == 5


def test_skill_is_current_until_a_tool_schema_changes(two_refunds: list[Trace]) -> None:
    specs = refund_specs()
    skill = compile_skill(two_refunds, "refund", specs=specs)
    assert skill_is_current(skill, specs)
    changed = [dataclasses.replace(specs[0], schema={"type": "object", "x": 1}), specs[1]]
    assert not skill_is_current(skill, changed)
    flipped = [specs[0], dataclasses.replace(specs[1], effect="irreversible")]
    assert not skill_is_current(skill, flipped)


def test_skill_is_not_current_when_a_tool_disappears(two_refunds: list[Trace]) -> None:
    specs = refund_specs()
    skill = compile_skill(two_refunds, "refund", specs=specs)
    assert not skill_is_current(skill, specs[:1])


def test_skill_compiled_without_specs_is_never_current(two_refunds: list[Trace]) -> None:
    skill = compile_skill(two_refunds, "refund")
    assert skill.schema_hashes == {}
    assert not skill_is_current(skill, refund_specs())


def test_source_carries_the_hashes_and_still_loads(two_refunds: list[Trace]) -> None:
    specs = refund_specs()
    skill = compile_skill(two_refunds, "refund", specs=specs)
    assert "SCHEMA_HASHES = {" in skill.source
    assert repr(schema_hash(specs[0])) in skill.source
    load_skill(skill)


def test_store_round_trips_schemas(tmp_path: Path, trace: Trace) -> None:
    tagged = dataclasses.replace(trace, schemas={"get_order": "abc123"})
    store = TraceStore(tmp_path / "t.sqlite")
    store.save(tagged)
    assert store.successful() == (tagged,)


def test_rows_written_before_schemas_existed_read_as_empty(tmp_path: Path) -> None:
    store = TraceStore(tmp_path / "t.sqlite")
    old = make_trace("go", ("w", {}, {}, "write"), run_id="old")
    store.save(old)
    with sqlite3.connect(tmp_path / "t.sqlite") as con:
        (body,) = con.execute("SELECT body FROM traces").fetchone()
        data = json.loads(body)
        del data["schemas"]
        con.execute("UPDATE traces SET body = ?", (json.dumps(data),))
    assert store.successful() == (old,)
    assert store.successful()[0].schemas == {}


async def test_plain_runs_record_the_schema_hash_of_every_tool_they_used(tmp_path: Path) -> None:
    from tests.toy_agent import ScriptedLLM, ToyEnv
    from tests.unit.test_core import build

    env = ToyEnv()
    wrapped = build(tmp_path, env, ScriptedLLM())
    await wrapped.run("Refund order 8821")
    (saved,) = TraceStore(tmp_path / "jit.sqlite").all_traces()
    expected = {s.name: schema_hash(s) for s in env.registry.specs()}
    assert saved.schemas == expected
