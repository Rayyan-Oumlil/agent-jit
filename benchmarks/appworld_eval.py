"""AppWorld evaluation: plain agent, cache baselines and agent-jit over the same train tasks.

Run inside the AppWorld venv with a local ``agent-jit`` install (``pip install -e .``):

    set APPWORLD_ROOT=...\root  &  set PYTHONUTF8=1
    python benchmarks/appworld_eval.py --llm mock --tasks 3
    python benchmarks/appworld_eval.py --llm haiku --tasks 5 --budget-tokens 600000

``--llm mock`` costs nothing and only proves the plumbing (it never solves a task). ``--llm haiku``
reads ``ANTHROPIC_API_KEY``, uses ``claude-haiku-5-5`` only, and stops when the shared token
budget is used up. Success is AppWorld's own evaluator. Note: agent-jit's success signal while
recording is that same evaluator (an oracle); a deployment would need its own signal.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict
from typing import Any

from appworld import AppWorld, load_task_ids
from appworld_check1 import ALWAYS, SYSTEM, load_function_docs, pick_apps

from agent_jit.adapters.anthropic import AnthropicLLM, BudgetExceeded
from agent_jit.adapters.appworld import AppWorldTools
from agent_jit.adapters.loop_agent import tool_loop_agent
from agent_jit.core import AgentJIT
from agent_jit.eval.baselines import ExactMatchCache, LoopReplay, PlainBaseline, SemanticCache
from agent_jit.eval.harness import (
    Episode,
    JitRunner,
    SwappableTools,
    baseline_runner,
    run_episodes,
)
from agent_jit.eval.metrics import cumulative_net_tokens, summarize
from agent_jit.ir import Message, Reply, ToolCallReq
from agent_jit.tools import LLMClient, ToolCaller, ToolSpec

MODEL = "claude-haiku-5-5"
MAX_TURNS = 12


class MockLLM:
    """Looks up the profile, then completes the task with a wrong answer. Plumbing only."""

    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Reply:
        if messages[0].content.startswith("You route"):
            return Reply(json.dumps({"skill": None, "params": {}}), tokens=5)
        calls = [c.name for m in messages for c in m.tool_calls]
        if "supervisor__show_profile" not in calls:
            return Reply("", (ToolCallReq("m1", "supervisor__show_profile", {}),), tokens=10)
        if "supervisor__complete_task" not in calls:
            args = {"answer": "mock", "status": "success"}
            return Reply("", (ToolCallReq("m2", "supervisor__complete_task", args),), tokens=10)
        return Reply("done", tokens=5)


async def agent(request: str, llm: LLMClient, tools: ToolCaller, history: Sequence[Message]) -> str:
    prompt = f"{SYSTEM}\n\nTask: {request}"
    if not history:
        messages = [Message("user", prompt)]
    else:  # fallback: keep the synthetic history, with the system text on the first message
        first, *rest = history
        messages = [Message(first.role, f"{SYSTEM}\n\nTask: {first.content}"), *rest]
    return await tool_loop_agent(request, llm, tools, messages, max_turns=MAX_TURNS)


def episodes(
    task_ids: Sequence[str], docs: dict[str, list[dict[str, Any]]], tag: str
) -> Iterator[Episode]:
    """One fresh world per task; the world stays open while its episode runs."""
    for task_id in task_ids:
        with AppWorld(
            task_id=task_id, experiment_name=f"eval_{tag}", timeout_seconds=None
        ) as world:
            instruction = world.task.instruction
            apps = (*ALWAYS, *pick_apps(instruction))
            task_docs = [t for app in apps for t in docs.get(app, [])]
            yield Episode(
                instruction,
                AppWorldTools(world, task_docs),
                lambda world=world: bool(world.evaluate().success),
            )


def _clock() -> Callable[[], float]:
    real = REAL_PERF_COUNTER
    return lambda: real()


def make_llm(kind: str, budget: int | None) -> LLMClient:
    if kind == "mock":
        return MockLLM()
    if budget is None:
        raise SystemExit("--budget-tokens is required with --llm haiku")
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise SystemExit("set ANTHROPIC_API_KEY in the environment (never on the command line)")
    from anthropic import AsyncAnthropic

    return AnthropicLLM(AsyncAnthropic(api_key=key), MODEL, budget)


REAL_PERF_COUNTER = (
    time.perf_counter
)  # AppWorld freezes time while a world is open: keep the real clock


async def run_system(
    name: str, llm: LLMClient, task_ids: Sequence[str], docs: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    if name == "jit":
        work = pathlib.Path(tempfile.mkdtemp(prefix="agentjit_"))
        swap = SwappableTools()
        wrapped = AgentJIT(work / "j.sqlite", 2, work / "skills").wrap(
            agent, llm, swap, swap.success
        )
        runner = JitRunner(wrapped, swap).run
    else:
        plain = PlainBaseline(agent, llm)
        baseline = {
            "plain": plain,
            "exact": ExactMatchCache(plain),
            "semantic": SemanticCache(plain),
            "loop": LoopReplay(plain),
        }[name]
        runner = baseline_runner(baseline)
    outcome = await run_episodes(
        episodes(task_ids, docs, name), runner, fatal=(BudgetExceeded,), clock=_clock()
    )
    return {
        "system": name,
        "summary": summarize(outcome.results),
        "cumulative_net_tokens": cumulative_net_tokens(outcome.results),
        "stopped": outcome.stopped,
        "episodes": [asdict(r) for r in outcome.results],
    }


async def main_async(args: argparse.Namespace) -> dict[str, Any]:
    docs = load_function_docs(pathlib.Path(os.environ["APPWORLD_ROOT"]))
    task_ids = load_task_ids("train")[:: args.stride][: args.tasks]
    llm = make_llm(args.llm, args.budget_tokens)
    runs = []
    for name in args.systems:
        run = await run_system(name, llm, task_ids, docs)
        print(name, run["summary"], run["stopped"] or "", flush=True)
        runs.append(run)
    meta = {"llm": args.llm, "tasks": task_ids, "budget_tokens": args.budget_tokens}
    return {"meta": meta, "runs": runs}


def main() -> None:
    default_out = pathlib.Path(__file__).parent / "results" / "appworld_eval.json"
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", choices=["mock", "haiku"], default="mock")
    parser.add_argument("--tasks", type=int, default=3)
    parser.add_argument("--stride", type=int, default=9)
    parser.add_argument("--budget-tokens", type=int, default=None)
    parser.add_argument("--systems", nargs="+", default=["plain", "jit"])
    parser.add_argument("--out", default=str(default_out))
    args = parser.parse_args()
    report = asyncio.run(main_async(args))
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
