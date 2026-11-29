"""The episode harness: the environment's check decides success, compile cost is attributed."""

from pathlib import Path

from agent_jit.adapters.loop_agent import tool_loop_agent
from agent_jit.core import AgentJIT
from agent_jit.eval.baselines import PlainBaseline
from agent_jit.eval.harness import (
    Episode,
    JitRunner,
    SwappableTools,
    baseline_runner,
    run_episodes,
)
from agent_jit.eval.metrics import cumulative_net_tokens
from tests.toy_agent import ROUTE_TOKENS, ScriptedLLM, ToyEnv

ORDERS = ["8821", "7730", "9001", "9002", "9003"]


def refund_episode(order: str) -> Episode:
    env = ToyEnv()
    return Episode(f"Refund order {order}", env.registry, lambda _: env.refunds[order] == 1)


async def noop_runner(episode: Episode) -> tuple[str, int, str]:
    return "answer", 7, "agent"


async def test_check_decides_success_not_the_runner() -> None:
    wrong = Episode("x", ToyEnv().registry, lambda _: False)
    right = Episode("y", ToyEnv().registry, lambda _: True)
    outcome = await run_episodes([wrong, right], noop_runner)
    assert [r.success for r in outcome.results] == [False, True]
    assert outcome.stopped is None


async def test_compile_token_deltas_attach_to_the_triggering_episode() -> None:
    spent = iter([0, 0, 40, 40])  # read once up front, then after each episode
    episodes = [Episode(str(i), ToyEnv().registry, lambda _: True) for i in range(3)]
    outcome = await run_episodes(episodes, noop_runner, compile_tokens=lambda: next(spent))
    assert [r.compile_tokens for r in outcome.results] == [0, 40, 0]
    assert cumulative_net_tokens(outcome.results) == [7, 54, 61]


async def test_runner_exception_is_recorded_and_the_run_continues() -> None:
    async def boom(episode: Episode) -> tuple[str, int, str]:
        if episode.request == "bad":
            raise RuntimeError("tool exploded")
        return "ok", 1, "agent"

    episodes = [Episode(n, ToyEnv().registry, lambda _: True) for n in ("bad", "good")]
    outcome = await run_episodes(episodes, boom)
    assert [(r.path, r.success) for r in outcome.results] == [("error", False), ("agent", True)]
    assert "tool exploded" in outcome.results[0].answer


async def test_check_exception_is_recorded_as_an_error_episode() -> None:
    def broken(answer: str) -> bool:
        raise ValueError("evaluator crashed")

    outcome = await run_episodes([Episode("x", ToyEnv().registry, broken)], noop_runner)
    assert outcome.results[0].path == "error"
    assert not outcome.results[0].success


class OutOfBudget(Exception):
    pass


async def test_fatal_exception_stops_the_run_and_keeps_the_interrupted_episode() -> None:
    meter = Meter()

    async def runner(episode: Episode) -> tuple[str, int, str]:
        if episode.request == "2":
            meter.tokens += 25
            raise OutOfBudget("spent")
        return "ok", 1, "agent"

    episodes = [Episode(str(i), ToyEnv().registry, lambda _: True) for i in range(1, 5)]
    outcome = await run_episodes(episodes, runner, fatal=(OutOfBudget,), llm_tokens=meter.read)
    assert [r.request for r in outcome.results] == ["1", "2"]
    assert (outcome.results[1].path, outcome.results[1].tokens) == ("stopped", 25)
    assert outcome.stopped == "OutOfBudget: spent"


class Meter:
    def __init__(self) -> None:
        self.tokens = 0

    def read(self) -> int:
        return self.tokens


async def test_tokens_come_from_the_llm_meter_even_when_the_episode_fails() -> None:
    meter = Meter()

    async def runner(episode: Episode) -> tuple[str, int, str]:
        meter.tokens += 30
        raise RuntimeError("turn cap")

    outcome = await run_episodes(
        [Episode("x", ToyEnv().registry, lambda _: True)], runner, llm_tokens=meter.read
    )
    assert (outcome.results[0].path, outcome.results[0].tokens) == ("error", 30)


async def test_meter_overrides_the_runner_reported_tokens() -> None:
    meter = Meter()

    async def runner(episode: Episode) -> tuple[str, int, str]:
        meter.tokens += 12
        return "a", 999, "agent"

    outcome = await run_episodes(
        [Episode("x", ToyEnv().registry, lambda _: True)], runner, llm_tokens=meter.read
    )
    assert outcome.results[0].tokens == 12


async def test_latency_excludes_the_environment_check() -> None:
    now = [0.0]

    async def runner(episode: Episode) -> tuple[str, int, str]:
        now[0] += 2.0
        return "a", 1, "agent"

    def check(answer: str) -> bool:
        now[0] += 50.0
        return True

    outcome = await run_episodes(
        [Episode("x", ToyEnv().registry, check)], runner, clock=lambda: now[0]
    )
    assert outcome.results[0].seconds == 2.0


async def test_plain_vs_jit_over_five_refunds(tmp_path: Path) -> None:
    plain = baseline_runner(PlainBaseline(tool_loop_agent, ScriptedLLM()))
    plain_out = await run_episodes([refund_episode(o) for o in ORDERS], plain)

    swap = SwappableTools()
    wrapped = AgentJIT(tmp_path / "j.sqlite", 2, tmp_path / "skills").wrap(
        tool_loop_agent, ScriptedLLM(), swap, swap.success
    )
    jit_out = await run_episodes([refund_episode(o) for o in ORDERS], JitRunner(wrapped, swap).run)

    assert all(r.success for r in plain_out.results)
    assert all(r.success for r in jit_out.results)
    assert [r.path for r in jit_out.results] == [
        "agent",
        "agent",
        "compiled",
        "compiled",
        "compiled",
    ]
    curve = cumulative_net_tokens(jit_out.results)
    assert [b - a for a, b in zip(curve[2:], curve[3:], strict=False)] == [ROUTE_TOKENS] * 2
    assert curve[-1] < cumulative_net_tokens(plain_out.results)[-1]


async def test_clock_is_injectable_for_environments_that_freeze_time() -> None:
    ticks = iter([10.0, 12.5])
    outcome = await run_episodes(
        [Episode("x", ToyEnv().registry, lambda _: True)], noop_runner, clock=lambda: next(ticks)
    )
    assert outcome.results[0].seconds == 2.5


async def test_check_receives_the_final_answer() -> None:
    seen: list[str] = []

    def check(answer: str) -> bool:
        seen.append(answer)
        return answer == "answer"

    outcome = await run_episodes([Episode("x", ToyEnv().registry, check)], noop_runner)
    assert seen == ["answer"]
    assert outcome.results[0].success


async def test_jit_success_signal_sees_the_answer(tmp_path: Path) -> None:
    swap = SwappableTools()
    wrapped = AgentJIT(tmp_path / "j.sqlite", 2, tmp_path / "skills").wrap(
        tool_loop_agent, ScriptedLLM(), swap, swap.success
    )
    episodes = [
        Episode(f"Refund order {o}", ToyEnv().registry, lambda a: a.startswith("Refunded"))
        for o in ORDERS
    ]
    outcome = await run_episodes(episodes, JitRunner(wrapped, swap).run)
    assert [r.path for r in outcome.results][2:] == ["compiled"] * 3
    assert all(r.success for r in outcome.results)
