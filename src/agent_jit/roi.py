"""ROI gate: compile only when the saved inner-loop tokens beat the router cost."""

from __future__ import annotations

from collections.abc import Sequence

from agent_jit.ir import Trace

# A starting estimate used before any router call has been observed. It is a configurable
# default, not a measurement.
DEFAULT_ROUTER_TOKENS = 100


def worth_compiling(traces: Sequence[Trace], router_tokens: int) -> bool:
    """True when the mean inner-loop tokens of ``traces`` exceed ``router_tokens``."""
    if router_tokens < 0:
        raise ValueError("router_tokens cannot be negative")
    if not traces:
        return False
    return sum(t.tokens for t in traces) / len(traces) > router_tokens
