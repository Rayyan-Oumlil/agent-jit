"""How the saving changes as traffic stops repeating its wording.

    python benchmarks/traffic_mix_eval.py [--per-type 6] [--seeds 11 12 13]

Mock policy only (free, deterministic). The support-desk workload with a share of its requests
reworded (paraphrases a compiled skill did not learn from). At share 1.0 every request has its
canonical wording and all are paraphrases (three wordings per request kind, each learned
separately, so paraphrases can still repeat among themselves). Reports tokens against the plain
agent, success and hit rate, per share and seed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
from typing import Any

from support_desk_eval import run_system

from agent_jit.eval.supportdesk import ScriptedDeskLLM, make_mixed_requests

SHARES = (1.0, 0.75, 0.5, 0.25, 0.0)


async def cell(share: float, seed: int, per_type: int) -> dict[str, Any]:
    requests = make_mixed_requests(per_type, seed, share)
    plain = await run_system("plain", ScriptedDeskLLM(), "", requests)
    jit = await run_system("jit", ScriptedDeskLLM(), "", requests)
    p, j = plain["summary"], jit["summary"]
    return {
        "canonical_share": share,
        "seed": seed,
        "plain_success": round(p["success_rate"] * p["episodes"]),
        "jit_success": round(j["success_rate"] * j["episodes"]),
        "episodes": j["episodes"],
        "hit_rate": round(j["hit_rate"], 3),
        "fallback_rate": round(j["fallback_rate"], 3),
        "plain_tokens": p["net_tokens"],
        "jit_tokens": j["net_tokens"],
        "token_change_pct": round(100 * (j["net_tokens"] / p["net_tokens"] - 1), 1),
    }


async def main_async(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = []
    for share in SHARES:
        for seed in args.seeds:
            row = await cell(share, seed, args.per_type)
            print(row, flush=True)
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-type", type=int, default=6)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 12, 13])
    parser.add_argument(
        "--out", default=str(pathlib.Path(__file__).parent / "results" / "traffic_mix_mock.json")
    )
    args = parser.parse_args()
    rows = asyncio.run(main_async(args))
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"per_type": args.per_type, "seeds": args.seeds, "llm": "scripted mock policy"}
    out.write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
