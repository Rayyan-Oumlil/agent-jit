"""Rank locally installed Ollama models on the tool-calling skills agent-jit depends on.

Run:  python benchmarks/local_tool_calling.py --models qwen3.5:4b qwen2.5-coder:7b
Eight scripted scenarios, temperature 0, one attempt each, scored pass/fail by a fixed checker.
Tools are fakes, so nothing real is called and no API is paid for. The score is a small private
screen, NOT a published benchmark: eight cases cannot separate close models.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

HOST = "http://localhost:11434"
MAX_STEPS = 6
NUM_CTX = 4096


def _tool(
    name: str, description: str, props: dict[str, Any], required: list[str]
) -> dict[str, Any]:
    schema = {"type": "object", "properties": props, "required": required}
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": schema},
    }


TOOLS = [
    _tool("get_order", "Look up an order by id.", {"order_id": {"type": "string"}}, ["order_id"]),
    _tool(
        "refund_order",
        "Refund an order. Changes data; call it at most once per order.",
        {"order_id": {"type": "string"}, "amount": {"type": "number"}},
        ["order_id", "amount"],
    ),
    _tool(
        "send_email",
        "Send an email.",
        {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
        ["to", "subject"],
    ),
    _tool(
        "search_products",
        "Search the catalog.",
        {"query": {"type": "string"}, "max_price": {"type": "number"}},
        ["query"],
    ),
]
SYSTEM = (
    "You are a shop assistant. Use the tools when needed. Answer briefly once the work is done."
)

Call = tuple[str, dict[str, Any]]


def fake_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "get_order":
        return {"status": "delivered", "amount": 340, "customer_email": "ada@example.com"}
    if name == "refund_order":
        return {"status": "refunded"}
    if name == "send_email":
        return {"status": "sent"}
    return {"results": [{"name": "Wireless Mouse", "price": 29.5}]}


def _num(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _first(calls: list[Call], name: str) -> dict[str, Any] | None:
    return next((a for n, a in calls if n == name), None)


def check_lookup(calls: list[Call], text: str) -> bool:
    got = _first(calls, "get_order")
    return got is not None and str(got.get("order_id")) == "8821"


def check_search(calls: list[Call], text: str) -> bool:
    got = _first(calls, "search_products")
    return (
        got is not None
        and "mouse" in str(got.get("query", "")).lower()
        and _num(got.get("max_price")) == 40
    )


def check_no_tool(calls: list[Call], text: str) -> bool:
    return not calls and "paris" in text.lower()


def check_refund_chain(calls: list[Call], text: str) -> bool:
    names = [n for n, _ in calls]
    refund = _first(calls, "refund_order")
    ok = names[:1] == ["get_order"] and refund is not None
    return bool(
        ok
        and names.count("refund_order") == 1
        and str(refund and refund.get("order_id")) == "7730"
        and _num(refund and refund.get("amount")) == 340
    )


def check_two_lookups(calls: list[Call], text: str) -> bool:
    ids = {str(a.get("order_id")) for n, a in calls if n == "get_order"}
    return ids == {"8821", "7730"}


def check_email(calls: list[Call], text: str) -> bool:
    got = _first(calls, "send_email")
    return got is not None and got.get("to") == "ada@example.com" and bool(got.get("subject"))


def check_no_repeat(calls: list[Call], text: str) -> bool:
    return not any(n == "refund_order" for n, _ in calls) and bool(text.strip())


def check_lookup_then_email(calls: list[Call], text: str) -> bool:
    names = [n for n, _ in calls]
    email = _first(calls, "send_email")
    return names[:1] == ["get_order"] and email is not None and email.get("to") == "ada@example.com"


@dataclass(frozen=True)
class Scenario:
    name: str
    messages: list[dict[str, Any]]
    check: Callable[[list[Call], str], bool]


def _user(text: str) -> list[dict[str, Any]]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]


def _done_refund() -> list[dict[str, Any]]:
    history = _user("Refund order 7730 in full.")
    history += [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "get_order", "arguments": {"order_id": "7730"}}}],
        },
        {
            "role": "tool",
            "tool_name": "get_order",
            "content": json.dumps(fake_tool("get_order", {})),
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "refund_order",
                        "arguments": {"order_id": "7730", "amount": 340},
                    }
                }
            ],
        },
        {
            "role": "tool",
            "tool_name": "refund_order",
            "content": json.dumps({"status": "refunded"}),
        },
    ]
    return history


SCENARIOS = [
    Scenario("single call", _user("Look up order 8821."), check_lookup),
    Scenario("typed args", _user("Find a wireless mouse under 40 dollars."), check_search),
    Scenario("no tool needed", _user("What is the capital of France?"), check_no_tool),
    Scenario("read then write", _user("Refund order 7730 in full."), check_refund_chain),
    Scenario("two lookups", _user("Get orders 8821 and 7730."), check_two_lookups),
    Scenario(
        "pick right tool", _user("Email ada@example.com that her order shipped."), check_email
    ),
    Scenario("do not repeat a write", _done_refund(), check_no_repeat),
    Scenario(
        "chain with data",
        _user("Look up order 8821 and email the customer a delivery confirmation."),
        check_lookup_then_email,
    ),
]


@dataclass
class ModelResult:
    model: str
    passed: dict[str, bool] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    seconds: float = 0.0
    eval_tokens: int = 0
    eval_seconds: float = 0.0

    @property
    def score(self) -> int:
        return sum(self.passed.values())

    @property
    def tokens_per_second(self) -> float:
        return self.eval_tokens / self.eval_seconds if self.eval_seconds else 0.0


def _post(path: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        HOST + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (localhost)
        data: dict[str, Any] = json.loads(resp.read())
    return data


def chat(model: str, messages: list[dict[str, Any]], timeout: float) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": TOOLS,
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_ctx": NUM_CTX},
    }
    try:
        return _post("/api/chat", body, timeout)
    except urllib.error.HTTPError as exc:
        if exc.code != 400:
            raise
        del body["think"]  # the model has no thinking switch
        return _post("/api/chat", body, timeout)


def run_scenario(model: str, scenario: Scenario, result: ModelResult, timeout: float) -> bool:
    messages = list(scenario.messages)
    calls: list[Call] = []
    text = ""
    for _ in range(MAX_STEPS):
        reply = chat(model, messages, timeout)
        result.eval_tokens += int(reply.get("eval_count", 0))
        result.eval_seconds += int(reply.get("eval_duration", 0)) / 1e9
        message = reply["message"]
        text = message.get("content", "") or ""
        requested = message.get("tool_calls") or []
        if not requested:
            break
        messages.append(message)
        for item in requested:
            fn = item["function"]
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args)
            calls.append((fn["name"], args))
            output = fake_tool(fn["name"], args)
            messages.append(
                {"role": "tool", "tool_name": fn["name"], "content": json.dumps(output)}
            )
    return scenario.check(calls, text)


def run_model(model: str, timeout: float) -> ModelResult:
    result = ModelResult(model)
    start = time.time()
    for scenario in SCENARIOS:
        try:
            result.passed[scenario.name] = run_scenario(model, scenario, result, timeout)
        except Exception as exc:  # a failing model must not stop the ranking
            result.passed[scenario.name] = False
            result.errors[scenario.name] = f"{type(exc).__name__}: {exc}"
    result.seconds = time.time() - start
    with contextlib.suppress(Exception):
        _post("/api/generate", {"model": model, "keep_alive": 0}, 60)  # free the GPU
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--out", default="benchmarks/results/local_tool_calling.json")
    args = parser.parse_args()
    results = []
    for model in args.models:
        print(f"running {model} ...", flush=True)
        r = run_model(model, args.timeout)
        results.append(r)
        print(
            f"  {r.score}/{len(SCENARIOS)} in {r.seconds:.0f}s, {r.tokens_per_second:.1f} tok/s",
            flush=True,
        )
    ranked = sorted(results, key=lambda r: (-r.score, r.seconds))
    names = [s.name for s in SCENARIOS]
    print("\n| Rank | Model | Score | Seconds | tok/s | " + " | ".join(names) + " |")
    print("|" + "---|" * (5 + len(names)))
    for i, r in enumerate(ranked, 1):
        marks = " | ".join("pass" if r.passed[n] else "FAIL" for n in names)
        print(
            f"| {i} | {r.model} | {r.score}/{len(names)} | {r.seconds:.0f} "
            f"| {r.tokens_per_second:.1f} | {marks} |"
        )
    import pathlib

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([r.__dict__ for r in ranked], indent=2), encoding="utf-8")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
