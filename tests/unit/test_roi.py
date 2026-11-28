import dataclasses

import pytest

from agent_jit.ir import Trace
from agent_jit.roi import DEFAULT_ROUTER_TOKENS, worth_compiling
from tests.conftest import make_trace


def with_tokens(*counts: int) -> list[Trace]:
    base = make_trace("go", ("w", {}, {}, "write"))
    return [dataclasses.replace(base, run_id=str(i), tokens=n) for i, n in enumerate(counts)]


def test_compiles_when_mean_tokens_exceed_the_router_estimate() -> None:
    assert worth_compiling(with_tokens(300, 200), router_tokens=200)  # mean 250


def test_equal_does_not_compile() -> None:
    assert not worth_compiling(with_tokens(200, 200), router_tokens=200)


def test_zero_token_traces_never_compile() -> None:
    assert not worth_compiling(with_tokens(0, 0), router_tokens=0)
    assert not worth_compiling(with_tokens(0, 0), router_tokens=DEFAULT_ROUTER_TOKENS)


def test_no_traces_is_false() -> None:
    assert not worth_compiling([], router_tokens=10)


def test_negative_estimate_raises() -> None:
    with pytest.raises(ValueError):
        worth_compiling(with_tokens(10), router_tokens=-1)


def test_default_is_a_positive_setting() -> None:
    assert DEFAULT_ROUTER_TOKENS > 0
