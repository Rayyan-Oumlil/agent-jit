"""Ablations: switch one safety rule off at a time and see what it was protecting.

    python benchmarks/ablation_eval.py [--per-type 6] [--seed 11]

Mock policy only (free, deterministic). Each variant runs agent-jit on the support-desk workload
twice: with the scripted router (which always picks the right skill) and with a *lazy* router that
picks the first skill whose parameters it can fill, whatever the request asks for. The lazy router
is a stand-in for a model that mis-routes. A rule that matters shows up as lost success under the
lazy router; a rule that does nothing here may still matter on other workloads. The rules are
disabled by patching module functions inside this script only; the library has no such switches.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import re
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest import mock

from support_desk_eval import run_system

from agent_jit import compiler, router
from agent_jit.eval.supportdesk import (
    ROUTE_TOKENS,
    ScriptedDeskLLM,
    _param_values,
    classify,
    make_requests,
)
from agent_jit.ir import Message, Reply
from agent_jit.tools import ToolSpec

SKILL_LINE = re.compile(r"- (\S+): e\.g\. (.+?); parameters: (.*)")


class LazyRouterLLM(ScriptedDeskLLM):
    """Routes to the first listed skill whose parameter names it can fill; ignores intent."""

    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Reply:
        prompt = messages[0].content
        if not prompt.startswith("You route"):
            return self._agent(messages)
        request = prompt.rsplit("Request: ", 1)[1]
        wanted = classify(request)
        body: dict[str, Any] = {"skill": None, "params": {}}
        if wanted is not None:
            values = _param_values(*wanted)
            for match in SKILL_LINE.finditer(prompt):
                names = [p.split(" ")[0] for p in match.group(3).split(", ") if p != "none"]
                if names and all(n in values for n in names):
                    body = {"skill": match.group(1), "params": {n: values[n] for n in names}}
                    break
        return Reply(json.dumps(body), tokens=ROUTE_TOKENS)


def _no_guards(traces: Any, reads: Any = None) -> tuple[Any, ...]:
    return ()


VARIANTS: dict[str, list[tuple[Any, str, Any]]] = {
    "full": [],
    "no request-shape gate": [(router, "_fits_shape", lambda *a, **k: True)],
    "no guards": [
        (compiler, "synthesize", _no_guards),
        (compiler, "_check_item_identity", lambda *a, **k: None),
    ],
    "no keep-all rule": [(compiler, "_dropped_steps", lambda *a, **k: False)],
    "no list-item identity check": [(compiler, "_check_item_identity", lambda *a, **k: None)],
}


@contextmanager
def disabled(patches: list[tuple[Any, str, Any]]) -> Iterator[None]:
    with ExitStack() as stack:
        for module, name, replacement in patches:
            stack.enter_context(mock.patch.object(module, name, replacement))
        yield


async def one(variant: str, lazy: bool, per_type: int, seed: int) -> dict[str, Any]:
    requests = make_requests(per_type, seed)
    inner = LazyRouterLLM() if lazy else ScriptedDeskLLM()
    with disabled(VARIANTS[variant]):
        run = await run_system("jit", inner, "", requests)
    summary = run["summary"]
    return {
        "variant": variant,
        "router": "lazy" if lazy else "scripted",
        "successes": round(summary["success_rate"] * summary["episodes"]),
        "episodes": summary["episodes"],
        "hit_rate": round(summary["hit_rate"], 3),
        "fallback_rate": round(summary["fallback_rate"], 3),
        "net_tokens": summary["net_tokens"],
        "wrong_by_kind": {
            k: v["episodes"] - v["success"]
            for k, v in run["by_kind"].items()
            if v["episodes"] - v["success"]
        },
    }


async def main_async(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = []
    for variant in VARIANTS:
        for lazy in (False, True):
            row = await one(variant, lazy, args.per_type, args.seed)
            print(row, flush=True)
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-type", type=int, default=6)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--out", default=str(pathlib.Path(__file__).parent / "results" / "ablation_mock.json")
    )
    args = parser.parse_args()
    rows = asyncio.run(main_async(args))
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"meta": {"per_type": args.per_type, "seed": args.seed}, "rows": rows}, indent=1)
    )


if __name__ == "__main__":
    main()
