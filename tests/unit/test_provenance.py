from typing import Any

import pytest

from agent_jit.ir import Refusal, Trace
from agent_jit.provenance import (
    TRANSFORMS,
    Const,
    FromStep,
    Param,
    bind_arguments,
    extract,
)
from tests.conftest import make_trace


def test_request_value_becomes_param_and_output_value_becomes_dependency(
    two_refunds: list[Trace],
) -> None:
    s0, s1 = bind_arguments(two_refunds)
    assert s0.args["order_id"] == Param("order_id", "str")
    assert s1.args["amount"] == FromStep(0, ("amount",))


def test_same_request_value_used_twice_reuses_one_param(two_refunds: list[Trace]) -> None:
    _, s1 = bind_arguments(two_refunds)
    assert s1.args["order_id"] == Param("order_id", "str")


def test_substring_of_a_longer_token_is_not_provenance() -> None:
    traces = [
        make_trace("order 8821", ("f", {"x": "821"}, {})),
        make_trace("order 7730", ("f", {"x": "730"}, {})),
    ]
    with pytest.raises(Refusal, match="x"):
        bind_arguments(traces)


def test_value_glued_to_a_letter_on_the_left_is_not_provenance() -> None:
    traces = [
        make_trace("order x8821", ("f", {"x": "8821"}, {})),
        make_trace("order x7730", ("f", {"x": "7730"}, {})),
    ]
    with pytest.raises(Refusal, match="x"):
        bind_arguments(traces)


def test_request_value_shorter_than_three_characters_is_not_provenance() -> None:
    traces = [
        make_trace("pick ab now", ("f", {"x": "ab"}, {})),
        make_trace("pick cd now", ("f", {"x": "cd"}, {})),
    ]
    with pytest.raises(Refusal, match="x"):
        bind_arguments(traces)


def test_value_equal_everywhere_is_const(two_refunds_with_reason: list[Trace]) -> None:
    assert bind_arguments(two_refunds_with_reason)[1].args["reason"] == Const("damaged")


def test_constant_needs_two_traces() -> None:
    with pytest.raises(Refusal, match="reason"):
        bind_arguments([make_trace("go", ("f", {"reason": "damaged"}, {}))])


def test_bool_and_none_are_only_constants() -> None:
    traces = [
        make_trace("flag true now", ("f", {"a": True, "b": None}, {})),
        make_trace("flag true too", ("f", {"a": True, "b": None}, {})),
    ]
    (step,) = bind_arguments(traces)
    assert step.args == {"a": Const(True), "b": Const(None)}


def test_ungrounded_varying_argument_refuses_naming_tool_and_argument() -> None:
    traces = [
        make_trace("go", ("send", {"note": "alpha"}, {})),
        make_trace("go", ("send", {"note": "beta"}, {})),
    ]
    with pytest.raises(Refusal, match=r"send\.note"):
        bind_arguments(traces)


def test_differing_tool_sequences_refuse() -> None:
    traces = [make_trace("go", ("a", {}, {})), make_trace("go", ("b", {}, {}))]
    with pytest.raises(Refusal, match="sequence"):
        bind_arguments(traces)


def test_no_traces_refuses() -> None:
    with pytest.raises(Refusal):
        bind_arguments([])


def test_differing_effect_across_traces_refuses() -> None:
    traces = [
        make_trace("go", ("a", {}, {}, "read")),
        make_trace("go", ("a", {}, {}, "write")),
    ]
    with pytest.raises(Refusal, match="effect"):
        bind_arguments(traces)


def test_int_argument_from_request_uses_to_int() -> None:
    traces = [
        make_trace("order 8821", ("f", {"order_id": 8821}, {})),
        make_trace("order 7730", ("f", {"order_id": 7730}, {})),
    ]
    (step,) = bind_arguments(traces)
    assert step.args["order_id"] == Param("order_id", "int", "to_int")


def test_case_changed_request_value_uses_lower() -> None:
    traces = [
        make_trace("status Shipped now", ("f", {"s": "shipped"}, {})),
        make_trace("status Pending now", ("f", {"s": "pending"}, {})),
    ]
    (step,) = bind_arguments(traces)
    assert step.args["s"] == Param("s", "str", "lower")


def test_clashing_param_names_get_a_suffix() -> None:
    traces = [
        make_trace("move 8821 to 4410", ("f", {"id": "8821"}, {}), ("g", {"id": "4410"}, {})),
        make_trace("move 7730 to 5520", ("f", {"id": "7730"}, {}), ("g", {"id": "5520"}, {})),
    ]
    s0, s1 = bind_arguments(traces)
    assert s0.args["id"] == Param("id", "str")
    assert s1.args["id"] == Param("id_2", "str")


def test_dependency_through_nested_json_and_transform() -> None:
    def trace(order: str, cust: int, when: str) -> Trace:
        return make_trace(
            f"history for {order}",
            ("get_order", {"order_id": order}, {"customer": {"ids": [cust]}, "at": when}, "read"),
            ("lookup", {"customer": str(cust), "day": when[:10]}, {}, "read"),
        )

    traces = [trace("8821", 501, "2026-01-05T10:00:00Z"), trace("7730", 902, "2026-02-17 08:30")]
    _, s1 = bind_arguments(traces)
    assert s1.args["customer"] == FromStep(0, ("customer", "ids", 0), "to_str")
    assert s1.args["day"] == FromStep(0, ("at",), "iso_date")


def test_failed_step_output_is_never_a_source() -> None:
    def trace(order: str, ref: str) -> Trace:
        return make_trace(
            f"do {order}",
            ("probe", {"order_id": order}, {"ref": ref}, "read", False),
            ("use", {"ref": ref}, {}, "write"),
        )

    with pytest.raises(Refusal, match=r"use\.ref"):
        bind_arguments([trace("8821", "AAA111"), trace("7730", "BBB222")])


def test_transforms_are_strict() -> None:
    assert TRANSFORMS["to_int"]("0042") == 42
    assert TRANSFORMS["to_str"](7) == "7"
    assert TRANSFORMS["strip"]("  a ") == "a"
    assert TRANSFORMS["iso_date"]("2026-01-05T10:00:00Z") == "2026-01-05"
    with pytest.raises(ValueError):
        TRANSFORMS["iso_date"]("not a date")
    with pytest.raises(TypeError):
        TRANSFORMS["to_int"](True)


def test_extract_walks_dicts_and_lists_and_fails_loudly() -> None:
    value: Any = {"a": [{"b": 5}]}
    assert extract(value, ("a", 0, "b")) == 5
    assert extract(value, ()) == value
    with pytest.raises(LookupError):
        extract(value, ("a", 3))
    with pytest.raises(LookupError):
        extract(value, ("a", "b"))


def _amount_trace(order: str, amount: int, request: str) -> Trace:
    return make_trace(
        request,
        ("get_order", {"order_id": order}, {"amount": amount, "order_id": order}, "read"),
        ("refund_order", {"order_id": order, "amount": amount}, {"status": "ok"}, "write"),
    )


def test_write_argument_matching_request_and_tool_output_is_ambiguous() -> None:
    traces = [
        _amount_trace("8821", 125, "refund 125 for order 8821"),
        _amount_trace("7730", 340, "refund 340 for order 7730"),
    ]
    with pytest.raises(Refusal, match=r"refund_order\.amount.*ambiguous"):
        bind_arguments(traces)


def test_write_argument_that_only_echoes_an_input_stays_a_request_param() -> None:
    traces = [
        _amount_trace("8821", 125, "refund order 8821"),
        _amount_trace("7730", 340, "refund order 7730"),
    ]
    _, refund = bind_arguments(traces)
    assert refund.args["order_id"] == Param("order_id", "str")


def test_read_argument_matching_request_and_tool_output_prefers_the_request() -> None:
    traces = [
        make_trace(
            "look at 8821 and 125",
            ("get_order", {"order_id": "8821"}, {"amount": 125}, "read"),
            ("peek", {"n": 125}, {}, "read"),
        ),
        make_trace(
            "look at 7730 and 340",
            ("get_order", {"order_id": "7730"}, {"amount": 340}, "read"),
            ("peek", {"n": 340}, {}, "read"),
        ),
    ]
    _, peek = bind_arguments(traces)
    assert peek.args["n"] == Param("n", "int", "to_int")


def test_output_path_into_a_later_list_element_is_not_bound() -> None:
    def trace(order: str, first: int, second: int) -> Trace:
        return make_trace(
            f"refund order {order}",
            ("get_lines", {"order_id": order}, {"lines": [{"p": first}, {"p": second}]}, "read"),
            ("refund_order", {"order_id": order, "amount": second}, {"status": "ok"}, "write"),
        )

    with pytest.raises(Refusal, match=r"refund_order\.amount"):
        bind_arguments([trace("8821", 5, 125), trace("7730", 6, 340)])


def test_output_path_into_list_element_zero_is_bound() -> None:
    def trace(order: str, first: int) -> Trace:
        return make_trace(
            f"refund order {order}",
            ("get_lines", {"order_id": order}, {"lines": [{"p": first}, {"p": 1}]}, "read"),
            ("refund_order", {"order_id": order, "amount": first}, {"status": "ok"}, "write"),
        )

    _, refund = bind_arguments([trace("8821", 125), trace("7730", 340)])
    assert refund.args["amount"] == FromStep(0, ("lines", 0, "p"))


def test_output_source_whose_type_varies_across_traces_is_not_bound() -> None:
    traces = [
        make_trace(
            "do 8821",
            ("probe", {"order_id": "8821"}, {"v": 5}, "read"),
            ("use", {"ref": "5"}, {}, "write"),
        ),
        make_trace(
            "do 7730",
            ("probe", {"order_id": "7730"}, {"v": "5"}, "read"),
            ("use", {"ref": "5"}, {}, "write"),
        ),
    ]
    (_, use) = bind_arguments(traces)
    assert use.args["ref"] == Const("5")
