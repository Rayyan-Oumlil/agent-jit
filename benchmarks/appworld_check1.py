"""Week-1 check 1: can a local tool-calling model finish AppWorld tasks through discrete tools?

Run inside the AppWorld venv (it imports ``appworld``), with a local Ollama server:

    set APPWORLD_ROOT=...\\root  &  set PYTHONUTF8=1
    python benchmarks/appworld_check1.py --models gemma4:e4b qwen3.5:9b nemotron-3-nano:4b

Tasks: every ninth train task (10 tasks, spread over scenarios). Tools: the function-calling docs
for ``supervisor`` and ``api_docs`` plus the apps whose name appears in the instruction (a keyword
router, not a measured LLM router). The agent ends a task by calling ``supervisor__complete_task``;
AppWorld's own evaluator then scores the final state. Local models only: no API spend.
Set CHECK1_TRACE_DIR to also save each task's message transcript.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any

from appworld import AppWorld, load_task_ids

OLLAMA = "http://localhost:11434"
MAX_TURNS = 12
MAX_NEW_TOKENS = 768
MAX_NUDGES = 3
OUTPUT_CHARS = 1500
TRACE_DIR = os.environ.get("CHECK1_TRACE_DIR", "")
ALWAYS = ("supervisor", "api_docs")
KEYWORDS = {
    "amazon": ("amazon",),
    "file_system": ("file system", "file_system", "directory", "folder"),
    "gmail": ("gmail", "email"),
    "phone": ("phone", "text message", "contact"),
    "simple_note": ("simple note", "simplenote", "simple_note", "note"),
    "splitwise": ("splitwise",),
    "spotify": ("spotify",),
    "todoist": ("todoist", "to-do", "todo"),
    "venmo": ("venmo",),
}
SYSTEM = (
    "You are an agent that completes tasks for a supervisor by calling app API tools. "
    "Most app tools need an access_token. To get one: call supervisor__show_profile for the email, "
    "supervisor__show_account_passwords for the app password, then call <app>__login with "
    "username=<email> and password=<app password>, and pass the returned access_token "
    "to later calls. "
    "When the task asks a question, finish by calling supervisor__complete_task with the answer. "
    "For an action with no answer, call it with no answer. Never invent data: read it with tools."
)
NUDGE = (
    "Do not ask me for information: use the tools. Follow the login steps, then call "
    "supervisor__complete_task when you are done."
)


@dataclass
class TaskRun:
    task_id: str
    apps: list[str]
    n_tools: int
    success: bool = False
    finished: bool = False
    turns: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    nudges: int = 0
    max_prompt_tokens: int = 0
    eval_tokens: int = 0
    seconds: float = 0.0
    error: str = ""


@dataclass
class ModelRun:
    model: str
    tasks: list[TaskRun] = field(default_factory=list)

    @property
    def successes(self) -> int:
        return sum(t.success for t in self.tasks)


def load_function_docs(root: pathlib.Path) -> dict[str, list[dict[str, Any]]]:
    docs: dict[str, list[dict[str, Any]]] = {}
    for path in (root / "data" / "api_docs" / "function_calling").glob("*.json"):
        tools = json.loads(path.read_text(encoding="utf-8"))
        docs[path.stem] = [{k: v for k, v in t.items() if k != "canary_string"} for t in tools]
    return docs


def pick_apps(instruction: str) -> list[str]:
    text = instruction.lower()
    return [app for app, words in KEYWORDS.items() if any(w in text for w in words)]


def post(path: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(
        OLLAMA + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            parsed: dict[str, Any] = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        if exc.code == 400 and "think" not in body:
            raise RuntimeError(f"HTTP 400: {exc.read()[:300]!r}") from exc
        raise
    return parsed


def chat(
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    num_ctx: int,
    timeout: float,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_ctx": num_ctx, "num_predict": MAX_NEW_TOKENS},
    }
    try:
        return post("/api/chat", body, timeout)
    except urllib.error.HTTPError as exc:
        if exc.code != 400:
            raise
        del body["think"]  # the model has no thinking switch
        return post("/api/chat", body, timeout)


def call_tool(world: AppWorld, name: str, args: dict[str, Any]) -> str:
    app, _, api = name.partition("__")
    if not api or not app.isidentifier() or not api.isidentifier():
        return f"Error: unknown tool {name!r}"
    out = world.execute(f"print(apis.{app}.{api}(**{args!r}))")
    return out[:OUTPUT_CHARS]


def run_task(
    model: str, task_id: str, docs: dict[str, list[dict[str, Any]]], num_ctx: int, timeout: float
) -> TaskRun:
    started = time.monotonic()
    with AppWorld(
        task_id=task_id, experiment_name="check1_" + model.replace(":", "_"), timeout_seconds=None
    ) as world:
        instruction = world.task.instruction
        apps = pick_apps(instruction)
        tools = [t for app in (*ALWAYS, *apps) for t in docs.get(app, [])]
        run = TaskRun(task_id, apps, len(tools))
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": instruction},
        ]
        try:
            for _ in range(MAX_TURNS):
                reply = chat(model, messages, tools, num_ctx, timeout)
                run.turns += 1
                run.eval_tokens += int(reply.get("eval_count", 0))
                prompt_tokens = int(reply.get("prompt_eval_count", 0))
                run.max_prompt_tokens = max(run.max_prompt_tokens, prompt_tokens)
                message = reply["message"]
                messages.append(message)
                calls = message.get("tool_calls") or []
                if not calls:
                    if run.nudges >= MAX_NUDGES:
                        break
                    run.nudges += 1
                    messages.append({"role": "user", "content": NUDGE})
                    continue
                for call in calls:
                    fn = call["function"]
                    run.tool_calls += 1
                    output = call_tool(world, fn["name"], dict(fn.get("arguments") or {}))
                    run.tool_errors += output.startswith(("Execution failed", "Error"))
                    messages.append({"role": "tool", "tool_name": fn["name"], "content": output})
                    run.finished = run.finished or fn["name"] == "supervisor__complete_task"
                if run.finished:
                    break
            run.success = bool(world.evaluate().success)
        except Exception as exc:  # record, never hide: the run is scored as a failure
            run.error = f"{type(exc).__name__}: {exc}"[:300]
        if TRACE_DIR:
            name = f"{model.replace(':', '_')}_{task_id}.json"
            (pathlib.Path(TRACE_DIR) / name).write_text(json.dumps(messages, indent=1))
    run.seconds = round(time.monotonic() - started, 1)
    return run


def main() -> None:
    default_out = pathlib.Path(__file__).parent / "results" / "appworld_check1.json"
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--stride", type=int, default=9)
    parser.add_argument("--num-ctx", type=int, default=16384)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--out", default=str(default_out))
    args = parser.parse_args()
    root = pathlib.Path(os.environ["APPWORLD_ROOT"])
    docs = load_function_docs(root)
    task_ids = load_task_ids("train")[:: args.stride]
    runs = []
    for model in args.models:
        run = ModelRun(model)
        for task_id in task_ids:
            result = run_task(model, task_id, docs, args.num_ctx, args.timeout)
            run.tasks.append(result)
            print(
                f"{model} {task_id} success={result.success} turns={result.turns} "
                f"tools={result.n_tools} {result.seconds}s {result.error}",
                flush=True,
            )
        print(f"== {model}: {run.successes}/{len(run.tasks)}", flush=True)
        runs.append(run)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([asdict(r) | {"successes": r.successes} for r in runs], indent=1))


if __name__ == "__main__":
    main()
