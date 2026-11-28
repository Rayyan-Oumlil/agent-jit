from typing import Any

import pytest
from agent_jit.guards import Guard, check, synthesize

from agent_jit.ir import Refusal, Trace
from tests.conftest import make_trace


def pair(*steps_a: tuple[Any, ...], steps_b: tuple[tuple[Any, ...], ...]) -> list[Trace]:
    return [make_trace("go", *steps_a, run_id="a"), make_trace("go", *steps_b, run_id="b")]


def find(guards: tuple[Guard, ...], step: int, path: tuple[str | int, ...], kind: str) -> Guard:
    return next(g for g in guards if (g.step, g.path, g.kind) == (step, path, kind))


def test_constant_status_before_write_becomes_equality(two_refunds: list[Trace]) -> None:
    guards = synthesize(two_refunds)
    g = find(guards, 0, ("status",), "equals")
    assert g.expected == "delivered"
    assert not check(g, {"status": "cancelled"})
    assert not check(g, {})


def test_write_own_result_status_is_checked(two_refunds: list[Trace]) -> None:
    assert find(synthesize(two_refunds), 1, ("status",), "equals").expected == "refunded"


def test_varying_number_gets_type_and_sign_not_equality(two_refunds: list[Trace]) -> None:
    kinds = {g.kind for g in synthesize(two_refunds) if g.path == ("amount",)}
    assert kinds == {"type", "non_null", "sign"}


def test_bool_is_not_an_int() -> None:
    g = Guard(0, ("n",), "type", "int")
    assert check(g, {"n": 5})
    assert not check(g, {"n": True})
    assert not check(Guard(0, ("n",), "sign", 1), {"n": True})


def test_empty_list_fails_non_empty() -> None:
    g = Guard(0, ("items",), "non_empty", True)
    assert check(g, {"items": [1]})
    assert not check(g, {"items": []})
    assert not check(g, {"items": None})


def test_list_with_same_length_gets_length_guard() -> None:
    traces = pair(
        ("r", {}, {"items": [1, 2]}, "read"),
        ("w", {}, {}, "write"),
        steps_b=(("r", {}, {"items": [3, 4]}, "read"), ("w", {}, {}, "write")),
    )
    g = find(synthesize(traces), 0, ("items",), "length")
    assert g.expected == 2
    assert not check(g, {"items": [1]})


def test_list_elements_are_walked_at_index_zero_only() -> None:
    traces = pair(
        ("r", {}, {"items": [{"k": "open"}, {"k": "x"}]}, "read"),
        ("w", {}, {}, "write"),
        steps_b=(("r", {}, {"items": [{"k": "open"}, {"k": "y"}]}, "read"), ("w", {}, {}, "write")),
    )
    guards = synthesize(traces)
    assert find(guards, 0, ("items", 0, "k"), "equals").expected == "open"
    assert not any(g.path[:2] == ("items", 1) for g in guards)


def test_bool_constant_becomes_equality() -> None:
    traces = pair(
        ("r", {}, {"eligible": True}, "read"),
        ("w", {}, {}, "write"),
        steps_b=(("r", {}, {"eligible": True}, "read"), ("w", {}, {}, "write")),
    )
    g = find(synthesize(traces), 0, ("eligible",), "equals")
    assert g.expected is True
    assert not check(g, {"eligible": 1})
    assert not check(g, {"eligible": False})


def test_equality_is_not_emitted_for_strings_with_digits_or_long_strings() -> None:
    long = "x" * 33
    traces = pair(
        ("r", {}, {"code": "A1", "text": long}, "read"),
        ("w", {}, {}, "write"),
        steps_b=(("r", {}, {"code": "A1", "text": long}, "read"), ("w", {}, {}, "write")),
    )
    kinds = {g.kind for g in synthesize(traces) if g.path in {("code",), ("text",)}}
    assert "equals" not in kinds


def test_no_equality_after_the_last_mutating_step() -> None:
    traces = pair(
        ("w", {}, {"status": "ok"}, "write"),
        ("r", {}, {"state": "done"}, "read"),
        steps_b=(("w", {}, {"status": "ok"}, "write"), ("r", {}, {"state": "done"}, "read")),
    )
    guards = synthesize(traces)
    assert find(guards, 0, ("status",), "equals")
    assert not any(g.step == 1 and g.kind == "equals" for g in guards)
    assert find(guards, 1, ("state",), "type").expected == "str"


@pytest.mark.parametrize(
    ("values", "fmt"),
    [
        (["3f2b8c1e-8c1e-4a52-9d6f-0123456789ab", "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"], "uuid"),
        (["a@b.co", "someone@example.org"], "email"),
        (["2026-01-05", "2026-02-17"], "iso_date"),
        (["501", "90210"], "digits"),
    ],
)
def test_varying_strings_with_a_fixed_format_get_a_format_guard(
    values: list[str], fmt: str
) -> None:
    traces = pair(
        ("r", {}, {"v": values[0]}, "read"),
        ("w", {}, {}, "write"),
        steps_b=(("r", {}, {"v": values[1]}, "read"), ("w", {}, {}, "write")),
    )
    g = find(synthesize(traces), 0, ("v",), "format")
    assert g.expected == fmt
    assert check(g, {"v": values[0]})
    assert not check(g, {"v": "not-it"})
    assert not check(g, {"v": 5})


def test_mixed_types_across_traces_get_no_guards() -> None:
    traces = pair(
        ("r", {}, {"v": None}, "read"),
        ("w", {}, {}, "write"),
        steps_b=(("r", {}, {"v": "x"}, "read"), ("w", {}, {}, "write")),
    )
    assert not any(g.path == ("v",) for g in synthesize(traces))


def test_failed_steps_get_no_guards() -> None:
    traces = pair(
        ("w", {}, {"error": "busy"}, "write", False),
        steps_b=(("w", {}, {"status": "ok"}, "write"),),
    )
    assert synthesize(traces) == ()


def test_differing_sequences_refuse() -> None:
    traces = pair(("a", {}, {}, "read"), steps_b=(("b", {}, {}, "read"),))
    with pytest.raises(Refusal):
        synthesize(traces)


def test_missing_path_fails_every_kind() -> None:
    for kind, expected in [("type", "int"), ("non_null", True), ("equals", "x"), ("sign", 1)]:
        assert not check(Guard(0, ("a", 0), kind, expected), {})  # type: ignore[arg-type]


def test_unknown_guard_kind_fails_loudly() -> None:
    with pytest.raises(ValueError):
        check(Guard(0, (), "bogus", 1), {})  # type: ignore[arg-type]
