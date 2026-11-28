from typing import Any

from agent_jit.branches import Discriminator, find_discriminator
from agent_jit.ir import Trace
from tests.conftest import make_trace


def group(
    kind: Any, second: str, n: int = 2, first_result: Any = None, ok: bool = True
) -> list[Trace]:
    out: list[Trace] = []
    for i in range(n):
        result = first_result if first_result is not None else {"kind": kind}
        out.append(
            make_trace(
                f"handle order {i}",
                ("get_order", {"order_id": str(i)}, result, "read", ok),
                (second, {"order_id": str(i)}, {"ok": True}, "write"),
                run_id=f"{second}{i}",
            )
        )
    return out


def test_status_field_separates_two_groups() -> None:
    found = find_discriminator([group("refund", "do_refund"), group("exchange", "do_exchange")])
    assert found == Discriminator(
        0,
        ("kind",),
        {("get_order", "do_refund"): "refund", ("get_order", "do_exchange"): "exchange"},
    )


def test_value_varying_inside_a_group_is_not_a_discriminator() -> None:
    mixed = group("refund", "do_refund")
    mixed[1] = group("exchange", "do_refund")[1]
    assert find_discriminator([mixed, group("exchange", "do_exchange")]) is None


def test_same_value_in_both_groups_is_not_a_discriminator() -> None:
    assert find_discriminator([group("x", "do_refund"), group("x", "do_exchange")]) is None


def test_digit_strings_and_numbers_are_not_discriminators() -> None:
    assert find_discriminator([group("tier1", "a"), group("tier2", "b")]) is None
    assert find_discriminator([group(1, "a"), group(2, "b")]) is None
    assert find_discriminator([group("x" * 33, "a"), group("y" * 33, "b")]) is None


def test_booleans_can_discriminate() -> None:
    found = find_discriminator([group(True, "a"), group(False, "b")])
    assert found is not None and found.values[("get_order", "a")] is True


def test_strict_prefix_groups_are_never_separable() -> None:
    short = [
        make_trace("x", ("get_order", {}, {"kind": "a"}, "read"), run_id=str(i)) for i in range(2)
    ]
    assert find_discriminator([short, group("b", "do_refund")]) is None


def test_three_groups_need_three_distinct_values() -> None:
    three = [group("a", "x"), group("b", "y"), group("c", "z")]
    found = find_discriminator(three)
    assert found is not None and set(found.values.values()) == {"a", "b", "c"}
    assert find_discriminator([group("a", "x"), group("b", "y"), group("a", "z")]) is None


def test_failed_prefix_steps_are_ignored() -> None:
    assert find_discriminator([group("a", "x", ok=False), group("b", "y")]) is None


def test_a_single_group_has_nothing_to_separate() -> None:
    assert find_discriminator([group("a", "x")]) is None
    assert find_discriminator([]) is None


def test_discriminator_can_live_in_a_nested_field() -> None:
    nested_a = group(None, "x", first_result={"meta": {"type": "gift"}})
    nested_b = group(None, "y", first_result={"meta": {"type": "return"}})
    found = find_discriminator([nested_a, nested_b])
    assert found is not None and found.path == ("meta", "type")
