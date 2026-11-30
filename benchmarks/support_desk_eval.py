"""Support-desk evaluation: plain agent, cache baselines and agent-jit on the same requests.

    python benchmarks/support_desk_eval.py --llm mock                      # free upper bound
    python benchmarks/support_desk_eval.py --llm ollama --model gemma4:e4b # local model, no API

``--llm mock`` plays a scripted competent policy (an upper bound, not a model). ``--llm ollama``
uses a local model at temperature 0 and counts the server's own tokens. Every episode gets a fresh
database; success is a check of that database or of the answer text. agent-jit records with the
same check as its success signal (an oracle), so only passing runs are compiled. The cache
baselines use a loose lexical similarity (0.5) so they can hit when requests differ only in an id.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import subprocess
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

from agent_jit.adapters.anthropic import AnthropicLLM
from agent_jit.adapters.loop_agent import tool_loop_agent
from agent_jit.adapters.ollama import OllamaLLM
from agent_jit.core import AgentJIT
from agent_jit.eval.baselines import ExactMatchCache, LoopReplay, PlainBaseline, SemanticCache
from agent_jit.eval.harness import (
    Episode,
    JitRunner,
    SwappableTools,
    baseline_runner,
    run_episodes,
)
from agent_jit.eval.metrics import EpisodeResult, cumulative_net_tokens, summarize
from agent_jit.eval.supportdesk import Desk, DeskRequest, ScriptedDeskLLM, make_requests
from agent_jit.ir import Message
from agent_jit.tools import LLMClient, ToolCaller
from agent_jit.tracer import RecordingLLM

SYSTEM = (
    "You are a support desk agent. Use the tools to do what the request asks, then answer in one "
    "short sentence. Never invent order or customer data: read it with tools."
)
SIMILARITY = 0.5
MAX_TURNS = 8
HAIKU = "claude-haiku-5-5"
SYSTEMS = ("plain", "exact", "semantic", "loop", "jit")


def make_agent(prefix: str) -> Any:
    async def agent(
        request: str, llm: LLMClient, tools: ToolCaller, history: Sequence[Message]
    ) -> str:
        messages = list(history) or [Message("user", request)]
        if prefix:
            first = messages[0]
            messages[0] = Message(first.role, f"{prefix}\n\nRequest: {first.content}")
        return await tool_loop_agent(request, llm, tools, messages, max_turns=MAX_TURNS)

    return agent


def episode_for(request: DeskRequest) -> Episode:
    desk = Desk(permissive=request.permissive)
    return Episode(request.text, desk, lambda answer: request.check(desk, answer))


async def run_system(
    name: str, inner: LLMClient, prefix: str, requests: Sequence[DeskRequest]
) -> dict[str, Any]:
    meter = RecordingLLM(inner)
    agent = make_agent(prefix)
    if name == "jit":
        work = pathlib.Path(tempfile.mkdtemp(prefix="agentjit_desk_"))
        swap = SwappableTools()
        wrapped = AgentJIT(work / "j.sqlite", 2, work / "skills").wrap(
            agent, meter, swap, swap.success
        )
        runner = JitRunner(wrapped, swap).run
    else:
        plain = PlainBaseline(agent, meter)
        baseline = {
            "plain": plain,
            "exact": ExactMatchCache(plain),
            "semantic": SemanticCache(plain, SIMILARITY),
            "loop": LoopReplay(plain, SIMILARITY),
        }[name]
        runner = baseline_runner(baseline)
    outcome = await run_episodes(
        [episode_for(r) for r in requests], runner, llm_tokens=lambda: meter.tokens
    )
    report: dict[str, Any] = {
        "system": name,
        "summary": summarize(outcome.results),
        "cumulative_net_tokens": cumulative_net_tokens(outcome.results),
        "by_kind": by_kind(requests, outcome.results),
        "stopped": outcome.stopped,
        "llm_calls": meter.calls,
        "episodes": [asdict(r) for r in outcome.results],
    }
    if name == "jit":
        report["refusals"] = list(wrapped.refusals)
        report["problems"] = list(wrapped.problems)
        report["skipped"] = list(wrapped.skipped)
    return report


def by_kind(requests: Sequence[DeskRequest], results: Sequence[EpisodeResult]) -> dict[str, Any]:
    table: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"episodes": 0, "success": 0, "tokens": 0, "paths": defaultdict(int)}
    )
    for request, result in zip(requests, results, strict=False):
        row = table[request.kind]
        row["episodes"] += 1
        row["success"] += int(result.success)
        row["tokens"] += result.tokens + result.compile_tokens
        row["paths"][result.path] += 1
    return {k: {**v, "paths": dict(v["paths"])} for k, v in table.items()}


def git_state() -> str:
    """HEAD and whether src/ differs from it, so a result file says which code produced it."""
    root = pathlib.Path(__file__).parent.parent
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", "src"], cwd=root, capture_output=True, text=True
        ).stdout.strip()
    except OSError:
        return "unknown"
    return (head or "unknown") + (" (src modified)" if dirty else "")


def make_llm(args: argparse.Namespace, careful: bool = False) -> LLMClient:
    if args.llm == "mock":
        return ScriptedDeskLLM(careful=careful)
    if args.llm == "ollama":
        return OllamaLLM(args.model)
    if args.budget_usd is None:
        raise SystemExit("--budget-usd (per system) is required with --llm haiku")
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise SystemExit("set ANTHROPIC_API_KEY in the environment (never on the command line)")
    from anthropic import AsyncAnthropic

    return AnthropicLLM(
        AsyncAnthropic(api_key=key), HAIKU, 10**9, max_output_tokens=512, budget_usd=args.budget_usd
    )


async def main_async(args: argparse.Namespace) -> dict[str, Any]:
    requests = make_requests(args.per_type, args.seed)
    prefix = "" if args.llm == "mock" else SYSTEM
    report: dict[str, Any] = {
        "meta": {
            "git_commit": git_state(),
            "llm": args.llm,
            "model": {"ollama": args.model, "haiku": HAIKU}.get(args.llm, "scripted mock policy"),
            "per_type": args.per_type,
            "seed": args.seed,
            "similarity_threshold": SIMILARITY,
            "requests": [r.text for r in requests],
            "success_signal": "database state or answer text (oracle), used to score and to record",
        },
        "runs": [],
    }
    for name in args.systems:
        inner = make_llm(args)
        run = await run_system(name, inner, prefix, requests)
        if isinstance(inner, AnthropicLLM):
            run["spent_usd_estimate"] = round(inner.spent_usd, 5)
            run["usage"] = inner.usage
        spent = run.get("spent_usd_estimate", "")
        print(name, run["summary"], run["stopped"] or "", spent, flush=True)
        report["runs"].append(run)
        args.save(report)
    return report


def main() -> None:
    default_out = pathlib.Path(__file__).parent / "results" / "support_desk_eval.json"
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", choices=["mock", "ollama", "haiku"], default="mock")
    parser.add_argument("--budget-usd", type=float, default=None, help="per system, haiku only")
    parser.add_argument("--model", default="gemma4:e4b")
    parser.add_argument("--per-type", type=int, default=6)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--systems", nargs="+", default=list(SYSTEMS), choices=SYSTEMS)
    parser.add_argument("--out", default=str(default_out))
    args = parser.parse_args()
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def save(report: dict[str, Any]) -> None:
        out.write_text(json.dumps(report, indent=1))

    args.save = save
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
