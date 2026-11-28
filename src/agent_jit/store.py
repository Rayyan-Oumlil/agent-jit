"""SQLite persistence for traces. Anything that is not plain JSON is refused loudly."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from agent_jit.ir import Trace, TraceStep


def _check_json(value: Any, where: str) -> None:
    if value is None or isinstance(value, bool | int | float | str):
        return
    if isinstance(value, list):
        for i, item in enumerate(value):
            _check_json(item, f"{where}[{i}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"non-string key {key!r} at {where}")
            _check_json(item, f"{where}.{key}")
        return
    raise TypeError(f"value of type {type(value).__name__} at {where} is not JSON")


def _to_json(trace: Trace) -> str:
    steps = []
    for s in trace.steps:
        _check_json(dict(s.args), f"step {s.index} args")
        _check_json(s.result, f"step {s.index} result")
        steps.append(
            {
                "index": s.index,
                "tool": s.tool,
                "args": dict(s.args),
                "result": s.result,
                "effect": s.effect,
                "ok": s.ok,
            }
        )
    return json.dumps(
        {
            "run_id": trace.run_id,
            "request": trace.request,
            "steps": steps,
            "answer": trace.answer,
            "tokens": trace.tokens,
            "success": trace.success,
            "schemas": dict(trace.schemas),
        }
    )


def _from_json(body: str) -> Trace:
    d = json.loads(body)
    steps = tuple(
        TraceStep(s["index"], s["tool"], s["args"], s["result"], s["effect"], s["ok"])
        for s in d["steps"]
    )
    return Trace(
        d["run_id"],
        d["request"],
        steps,
        d["answer"],
        d["tokens"],
        d["success"],
        d.get("schemas", {}),
    )


class TraceStore:
    def __init__(self, path: str | Path) -> None:
        self._path = str(path)
        with self._connect() as con:
            con.execute(
                "CREATE TABLE IF NOT EXISTS traces ("
                "run_id TEXT PRIMARY KEY, success INTEGER, body TEXT NOT NULL)"
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self._path)
        try:
            with con:
                yield con
        finally:
            con.close()

    def save(self, trace: Trace) -> None:
        body = _to_json(trace)
        success = None if trace.success is None else int(trace.success)
        with self._connect() as con:
            con.execute(
                "INSERT INTO traces (run_id, success, body) VALUES (?, ?, ?)",
                (trace.run_id, success, body),
            )

    def successful(self) -> tuple[Trace, ...]:
        with self._connect() as con:
            rows = con.execute(
                "SELECT body FROM traces WHERE success = 1 ORDER BY rowid"
            ).fetchall()
        return tuple(_from_json(r[0]) for r in rows)

    def all_traces(self) -> tuple[Trace, ...]:
        """Every saved trace, including failed and unconfirmed ones, oldest first."""
        with self._connect() as con:
            rows = con.execute("SELECT body FROM traces ORDER BY rowid").fetchall()
        return tuple(_from_json(r[0]) for r in rows)
