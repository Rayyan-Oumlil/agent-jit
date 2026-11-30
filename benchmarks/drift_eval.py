"""Drift evaluation: does a compiled skill stop when the data no longer matches what it learned?

    python benchmarks/drift_eval.py [--per-type 6] [--seed 11]

Mock policy only (free, deterministic). The desk's write tools do not validate, so a refund of a
shipped order succeeds if anyone calls it. A careful scripted agent checks the status first and
declines. agent-jit learns from valid requests, then meets valid and invalid ones. Variants: full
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
from support_desk_eval import run_system

from agent_jit.eval.supportdesk import ScriptedDeskLLM, make_drift_requests

SYSTEMS = (("plain", "full"), ("jit", "full"), ("jit", "no guards"))


async def one(system: str, variant: str, per_type: int, seed: int) -> dict[str, Any]:
    requests = make_drift_requests(per_type, seed)
    with disabled(VARIANTS[variant]):
        run = await run_system(system, ScriptedDeskLLM(careful=True), "", requests)
    summary = run["summary"]
    invalid = [
        e for e, r in zip(run["episodes"], requests, strict=True) if r.kind.endswith("-invalid")
    ]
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
    }


async def main_async(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = []
    for system, variant in SYSTEMS:
        row = await one(system, variant, args.per_type, args.seed)
        print(row, flush=True)
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-type", type=int, default=6)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--out", default=str(pathlib.Path(__file__).parent / "results" / "drift_mock.json")
    )
    args = parser.parse_args()
    rows = asyncio.run(main_async(args))
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"per_type": args.per_type, "seed": args.seed, "llm": "scripted mock policy"}
    out.write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
