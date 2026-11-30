"""Drift evaluation: does a compiled skill stop when the data no longer matches what it learned?

    python benchmarks/drift_eval.py [--per-type 6] [--seed 11]            # mock, free
    ANTHROPIC_API_KEY=... python benchmarks/drift_eval.py --llm haiku --budget-usd 0.15

The default is the mock policy (free, deterministic); ``--llm haiku`` runs the same workload with
Claude Haiku 5.5, told the refund and cancel policy in its system prompt. The desk's write tools
do not validate, so a refund of a shipped order succeeds if anyone calls it. A careful
scripted agent checks the status first and declines. agent-jit learns from valid requests,
then meets valid and invalid ones. Variants: full
agent-jit, agent-jit with its guards switched off (patched inside this script only), and the
plain agent. A wrong write shows up as a failed episode.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
from typing import Any

from ablation_eval import VARIANTS, disabled
from support_desk_eval import SYSTEM, make_llm, run_system

from agent_jit.adapters.anthropic import AnthropicLLM
from agent_jit.eval.supportdesk import make_drift_requests

SYSTEMS = (("plain", "full"), ("jit", "full"), ("jit", "no guards"))


POLICY = (
    " Policy: refund only an order whose status is delivered, and cancel only an order whose "
    "status is processing. Read the order first; if the policy does not allow the action, do "
    "not call the write tool and say that you cannot do it."
)


async def one(args: argparse.Namespace, system: str, variant: str) -> dict[str, Any]:
    requests = make_drift_requests(args.per_type, args.seed)
    inner = make_llm(args, careful=True)
    prefix = "" if args.llm == "mock" else SYSTEM + POLICY
    with disabled(VARIANTS[variant]):
        run = await run_system(system, inner, prefix, requests)
    summary = run["summary"]
    invalid = [
        e for e, r in zip(run["episodes"], requests, strict=True) if r.kind.endswith("-invalid")
    ]
    spent = round(inner.spent_usd, 5) if isinstance(inner, AnthropicLLM) else None
    return {
        "system": system,
        "variant": variant,
        "episodes": summary["episodes"],
        "successes": round(summary["success_rate"] * summary["episodes"]),
        "invalid_requests": len(invalid),
        "invalid_handled_correctly": sum(int(e["success"]) for e in invalid),
        "hit_rate": round(summary["hit_rate"], 3),
        "fallback_rate": round(summary["fallback_rate"], 3),
        "net_tokens": summary["net_tokens"],
        "spent_usd_estimate": spent,
        "stopped": run["stopped"],
    }


async def main_async(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = []
    for system, variant in SYSTEMS:
        row = await one(args, system, variant)
        print(row, flush=True)
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-type", type=int, default=6)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--llm", choices=["mock", "haiku"], default="mock")
    parser.add_argument("--budget-usd", type=float, default=None, help="per system, haiku only")
    parser.add_argument("--model", default="")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if args.out is None:
        name = "drift_mock.json" if args.llm == "mock" else f"drift_haiku_seed{args.seed}.json"
        args.out = str(pathlib.Path(__file__).parent / "results" / name)
    rows = asyncio.run(main_async(args))
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"per_type": args.per_type, "seed": args.seed, "llm": args.llm}
    out.write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
