import pytest

from agent_jit.core import RunResult
from agent_jit.stats import CircuitBreaker, RunStats, StatsBook


def feed(breaker: CircuitBreaker, skill: str, pattern: str) -> None:
    for ch in pattern:
        breaker.record(skill, fell_back=ch == "F")


def test_not_tripped_below_min_runs() -> None:
    breaker = CircuitBreaker()
    feed(breaker, "s", "FFFF")
    assert not breaker.tripped("s")


def test_exactly_half_does_not_trip() -> None:
    breaker = CircuitBreaker()
    feed(breaker, "s", "HFHFHFHFHF")
    assert not breaker.tripped("s")


def test_more_than_half_trips_and_stays_tripped() -> None:
    breaker = CircuitBreaker()
    feed(breaker, "s", "HFHFHFHFFF")
    assert breaker.tripped("s")
    feed(breaker, "s", "H" * 30)
    assert breaker.tripped("s")


def test_only_the_last_window_counts() -> None:
    breaker = CircuitBreaker(window=3, min_runs=3)
    feed(breaker, "s", "HHHFF")  # last three runs: H F F, though overall only 2 of 5 fell back
    assert breaker.tripped("s")


def test_skills_are_tracked_independently() -> None:
    breaker = CircuitBreaker()
    feed(breaker, "a", "FFFFFF")
    feed(breaker, "b", "HHHHHH")
    assert breaker.tripped("a") and not breaker.tripped("b") and not breaker.tripped("unseen")


def test_custom_window_and_rate() -> None:
    breaker = CircuitBreaker(window=4, min_runs=2, max_fallback_rate=0.25)
    feed(breaker, "s", "HF")
    assert breaker.tripped("s")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window": 0},
        {"min_runs": 0},
        {"window": 3, "min_runs": 4},
        {"max_fallback_rate": -0.1},
        {"max_fallback_rate": 1.1},
    ],
)
def test_invalid_configuration_raises(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        CircuitBreaker(**kwargs)  # type: ignore[arg-type]


def test_stats_book_sums_every_token_category() -> None:
    book = StatsBook()
    assert book.snapshot() == RunStats(0, 0, 0, 0, 0, 0, 0)
    book.add(RunResult("a", "plain", 3, 0, 150, 0))
    book.add(RunResult("b", "compiled", 0, 20, 0, 50))
    book.add(RunResult("c", "fallback", 2, 20, 100, 0))
    assert book.snapshot() == RunStats(
        plain=1,
        compiled=1,
        fallback=1,
        router_tokens=40,
        inner_tokens=250,
        phrasing_tokens=50,
        compile_tokens=0,
    )
