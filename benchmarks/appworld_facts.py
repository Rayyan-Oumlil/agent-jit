"""Reproduce the AppWorld facts quoted in docs/week1-appworld-checks.md.

Run inside the AppWorld venv:  set APPWORLD_ROOT=...\root & set PYTHONUTF8=1
                               python benchmarks/appworld_facts.py
Writes benchmarks/results/appworld_facts.json. No model is called.
"""

from __future__ import annotations

import json
import os
import pathlib

from appworld import AppWorld, load_task_ids

TASK = "82e2fac_1"  # train task whose answer is fixed: "a love that never was"
ANSWER = "a love that never was"


def dir_bytes(path: pathlib.Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def main() -> None:
    root = pathlib.Path(os.environ["APPWORLD_ROOT"])
    docs_dir = root / "data" / "api_docs" / "function_calling"
    tools = {}
    for path in sorted(docs_dir.glob("*.json")):
        text = path.read_text(encoding="utf-8")
        docs = json.loads(text)
        sent = [{k: v for k, v in d.items() if k != "canary_string"} for d in docs]
        tools[path.stem] = {
            "tools": len(docs),
            "file_chars": len(text),  # pretty-printed on disk
            "sent_chars": len(json.dumps(sent)),  # compact, canary removed: what a model is sent
        }
    with AppWorld(task_id=TASK, experiment_name="facts_scorer", timeout_seconds=None) as world:
        allowed = list(world.task.allowed_apps)
        wrong = bool(world.evaluate().success)  # nothing submitted
    with AppWorld(task_id=TASK, experiment_name="facts_scorer", timeout_seconds=None) as world:
        world.execute(f"print(apis.supervisor.complete_task(answer={ANSWER!r}))")
        right = bool(world.evaluate().success)
    facts = {
        "data_bytes": dir_bytes(root / "data"),
        "function_calling_tools_total": sum(t["tools"] for t in tools.values()),
        "function_calling_file_chars_total": sum(t["file_chars"] for t in tools.values()),
        "function_calling_sent_chars_total": sum(t["sent_chars"] for t in tools.values()),
        "per_app": tools,
        "splits": {s: len(load_task_ids(s)) for s in ("train", "dev")},
        "task_allowed_apps": {TASK: allowed},
        "scorer_check": {"nothing_submitted": wrong, "known_answer_submitted": right},
    }
    out = pathlib.Path(__file__).parent / "results" / "appworld_facts.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(facts, indent=1))
    print(json.dumps({k: v for k, v in facts.items() if k != "per_app"}))


if __name__ == "__main__":
    main()
