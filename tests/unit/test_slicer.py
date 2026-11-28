from collections.abc import Sequence

from agent_jit.ir import TraceStep
from agent_jit.slicer import slice_trace
from tests.conftest import make_trace


def tools(steps: Sequence[TraceStep]) -> list[str]:
    return [s.tool for s in steps]


def test_check_only_read_before_write_is_kept() -> None:
    t = make_trace(
        "refund 8821",
        ("check_eligibility", {"order_id": "8821"}, {"eligible": True}, "read"),
        ("refund", {"order_id": "8821"}, {"status": "ok"}, "write"),
        answer="done",
    )
    assert tools(slice_trace(t).steps) == ["check_eligibility", "refund"]


def test_unused_read_after_last_write_is_removed() -> None:
    t = make_trace(
        "refund 8821",
        ("refund", {"order_id": "8821"}, {"status": "ok"}, "write"),
        ("peek", {"order_id": "8821"}, {"secret": "zzz-unrelated"}, "read"),
        answer="done",
    )
    assert tools(slice_trace(t).steps) == ["refund"]


def test_read_after_last_write_that_feeds_the_answer_is_kept() -> None:
    t = make_trace(
        "refund 8821",
        ("refund", {"order_id": "8821"}, {"status": "ok"}, "write"),
        ("get_balance", {"order_id": "8821"}, {"balance": 75}, "read"),
        answer="Refunded. Balance is 75.",
    )
    assert tools(slice_trace(t).steps) == ["refund", "get_balance"]


def test_read_chain_after_last_write_is_kept_through_a_later_argument() -> None:
    t = make_trace(
        "refund 8821",
        ("refund", {"order_id": "8821"}, {"status": "ok"}, "write"),
        ("find", {"order_id": "8821"}, {"ref": "REF-991"}, "read"),
        ("describe", {"ref": "REF-991"}, {"text": "hello"}, "read"),
        answer="It says hello",
    )
    assert tools(slice_trace(t).steps) == ["refund", "find", "describe"]


def test_failed_read_is_removed_and_indexes_are_contiguous() -> None:
    t = make_trace(
        "refund 8821",
        ("lookup", {"order_id": "8821"}, {"error": "timeout"}, "read", False),
        ("check", {"order_id": "8821"}, {"eligible": True}, "read"),
        ("refund", {"order_id": "8821"}, {"status": "ok"}, "write"),
    )
    sliced = slice_trace(t)
    assert tools(sliced.steps) == ["check", "refund"]
    assert [s.index for s in sliced.steps] == [0, 1]


def test_failed_write_is_kept() -> None:
    t = make_trace(
        "refund 8821",
        ("refund", {"order_id": "8821"}, {"error": "busy"}, "write", False),
        ("refund", {"order_id": "8821"}, {"status": "ok"}, "write"),
    )
    assert tools(slice_trace(t).steps) == ["refund", "refund"]


def test_irreversible_counts_as_mutating() -> None:
    t = make_trace(
        "wire 8821",
        ("check", {"order_id": "8821"}, {"eligible": True}, "read"),
        ("wire", {"order_id": "8821"}, {"status": "ok"}, "irreversible"),
        ("peek", {}, {"x": "unrelated"}, "read"),
    )
    assert tools(slice_trace(t).steps) == ["check", "wire"]


def test_read_between_two_writes_is_kept() -> None:
    t = make_trace(
        "go",
        ("w1", {}, {"a": 1}, "write"),
        ("check", {}, {"ok": True}, "read"),
        ("w2", {}, {"b": 2}, "write"),
    )
    assert tools(slice_trace(t).steps) == ["w1", "check", "w2"]


def test_trace_without_writes_keeps_only_reads_that_feed_the_answer() -> None:
    t = make_trace(
        "what is the status of 8821",
        ("noise", {}, {"junk": "qqq-nothing"}, "read"),
        ("get_order", {"order_id": "8821"}, {"status": "delivered"}, "read"),
        answer="Order 8821 is delivered.",
    )
    assert tools(slice_trace(t).steps) == ["get_order"]


def test_slicing_does_not_mutate_the_original() -> None:
    t = make_trace(
        "x",
        ("bad", {}, {"error": "e"}, "read", False),
        ("w", {}, {"ok": 1}, "write"),
    )
    slice_trace(t)
    assert len(t.steps) == 2 and t.steps[1].index == 1
