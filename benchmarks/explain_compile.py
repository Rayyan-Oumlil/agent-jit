"""Explain why agent-jit did or did not compile the traces of an evaluation run (no model calls).

    python benchmarks/explain_compile.py --db J.SQLITE --docs FUNCTION_CALLING_DIR --out OUT.JSON

Groups the successful traces by their exact tool sequence and tries to compile every group with at
least two traces, recording the refusal message. Only counts and messages are written, never tool
outputs, because the traces contain dataset records.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib

from agent_jit.adapters.appworld import specs_from_docs
from agent_jit.compiler import compile_skill
from agent_jit.ir import Refusal
from agent_jit.store import TraceStore


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True)
    parser.add_argument("--docs", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    docs = [
        t
        for f in sorted(pathlib.Path(args.docs).glob("*.json"))
        for t in json.loads(f.read_text(encoding="utf-8"))
    ]
    specs = {s.name: s for s in specs_from_docs(docs)}
    store = TraceStore(args.db)
    every, good = store.all_traces(), store.successful()
    groups: dict[tuple[str, ...], list[int]] = collections.defaultdict(list)
    for i, trace in enumerate(good):
        groups[tuple(s.tool for s in trace.steps)].append(i)
    tried = []
    for key, members in groups.items():
        if len(members) < 2:
            continue
        needed = [specs[n] for n in dict.fromkeys(key) if n in specs]
        try:
            compile_skill([good[i] for i in members], "explain", 2, needed)
            outcome = "compiles"
        except Refusal as exc:
            outcome = f"refused: {exc}"
        tried.append({"traces": len(members), "steps": len(key), "outcome": outcome})
    report = {
        "traces": len(every),
        "successful_traces": len(good),
        "distinct_tool_sequences_among_successful": len(groups),
        "groups_with_two_or_more_traces": tried,
        "step_counts": [len(t.steps) for t in every],
    }
    out = pathlib.Path(args.out)
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
