"""Write-ahead journal for mutating tool calls.

Before a mutating call runs, a ``pending`` row is committed. Afterwards it becomes ``done``,
``failed`` (the tool raised ``ToolRejected``: nothing happened) or ``unknown`` (we cannot tell).
Once a run has an ``unknown`` or leftover ``pending`` row, it performs no further mutating call.

What this guarantees: the runtime never *knowingly* repeats a mutating call within a run. It is
not exactly-once, and a fallback LLM that repeats a call with different arguments is not caught.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from agent_jit.ir import OutcomeUnknown, ToolRejected
from agent_jit.tools import ToolCaller, ToolSpec

Status = Literal["pending", "done", "failed", "unknown"]


def _normalize(value: Any) -> Any:
    """Spell an integral float (125.0) like the int it equals, so replay sees the same call."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalize(v) for v in value]
    return value


def canonical(args: Mapping[str, Any]) -> str:
    """Stable JSON for an argument mapping; raises ``TypeError`` or ``ValueError`` if not JSON."""
    return json.dumps(
        _normalize(dict(args)), sort_keys=True, separators=(",", ":"), allow_nan=False
    )


@dataclass(frozen=True)
class _DoneRow:
    result: str | None  # JSON text, or None when the result could not be stored


class Journal:
    def __init__(self, path: str | Path) -> None:
        self._path = str(path)
        with self._connect() as con:
            con.execute(
                "CREATE TABLE IF NOT EXISTS journal ("
                "run_id TEXT NOT NULL, seq INTEGER NOT NULL, tool TEXT NOT NULL, "
                "args TEXT NOT NULL, status TEXT NOT NULL, result TEXT, "
                "PRIMARY KEY (run_id, seq))"
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self._path)
        try:
            with con:
                yield con
        finally:
            con.close()

    def begin(self, run_id: str, tool: str, args: Mapping[str, Any]) -> int:
        """Commit a ``pending`` row and return its sequence number within the run."""
        text = canonical(args)
        with self._connect() as con:
            row = con.execute(
                "SELECT COALESCE(MAX(seq), -1) + 1 FROM journal WHERE run_id = ?", (run_id,)
            ).fetchone()
            seq = int(row[0])
            con.execute(
                "INSERT INTO journal (run_id, seq, tool, args, status) "
                "VALUES (?, ?, ?, ?, 'pending')",
                (run_id, seq, tool, text),
            )
        return seq

    def finish(self, run_id: str, seq: int, status: Status, result: str | None = None) -> None:
        with self._connect() as con:
            con.execute(
                "UPDATE journal SET status = ?, result = ? WHERE run_id = ? AND seq = ?",
                (status, result, run_id, seq),
            )

    def status(self, run_id: str, tool: str, args: Mapping[str, Any]) -> Status | None:
        """Status of the latest row for this exact call, or None if it was never journaled."""
        with self._connect() as con:
            row = con.execute(
                "SELECT status FROM journal WHERE run_id = ? AND tool = ? AND args = ? "
                "ORDER BY seq DESC LIMIT 1",
                (run_id, tool, canonical(args)),
            ).fetchone()
        return None if row is None else _as_status(row[0])

    def blocked(self, run_id: str) -> bool:
        """True when the run has a row whose outcome is unknown or never finished."""
        with self._connect() as con:
            row = con.execute(
                "SELECT 1 FROM journal WHERE run_id = ? AND status IN ('unknown', 'pending') "
                "LIMIT 1",
                (run_id,),
            ).fetchone()
        return row is not None

    def find_done(self, run_id: str, tool: str, args: Mapping[str, Any]) -> _DoneRow | None:
        with self._connect() as con:
            row = con.execute(
                "SELECT result FROM journal WHERE run_id = ? AND tool = ? AND args = ? "
                "AND status = 'done' ORDER BY seq DESC LIMIT 1",
                (run_id, tool, canonical(args)),
            ).fetchone()
        return None if row is None else _DoneRow(row[0])


_STATUSES: dict[str, Status] = {
    "pending": "pending",
    "done": "done",
    "failed": "failed",
    "unknown": "unknown",
}


def _as_status(value: str) -> Status:
    try:
        return _STATUSES[value]
    except KeyError:
        raise ValueError(f"corrupt journal row: unknown status {value!r}") from None


class JournaledTools:
    """A ``ToolCaller`` that journals and de-duplicates the mutating calls of one run."""

    def __init__(self, inner: ToolCaller, journal: Journal, run_id: str) -> None:
        self._inner = inner
        self._journal = journal
        self._run_id = run_id
        self._replay = False
        self._lock = asyncio.Lock()

    def start_replay(self) -> None:
        """From now on, a call already ``done`` in this run returns its stored result."""
        self._replay = True

    def specs(self) -> tuple[ToolSpec, ...]:
        return self._inner.specs()

    def spec(self, name: str) -> ToolSpec:
        return self._inner.spec(name)

    async def call(self, name: str, args: Mapping[str, Any]) -> Any:
        spec = self._inner.spec(name)
        if spec.effect == "read":
            return await self._inner.call(name, args)
        canonical(args)  # refuse non-JSON arguments before anything can happen
        async with self._lock:
            if self._journal.blocked(self._run_id):
                raise OutcomeUnknown(
                    f"run {self._run_id} has a mutating call with an unknown outcome; "
                    "a human must check before anything else is written"
                )
            if self._replay:
                done = self._journal.find_done(self._run_id, name, args)
                if done is not None:
                    return self._stored(name, done)
            seq = self._journal.begin(self._run_id, name, args)
            return await self._execute(spec, args, seq)

    def _stored(self, name: str, done: _DoneRow) -> Any:
        if done.result is None:
            raise OutcomeUnknown(f"{name} already ran but its result was not stored")
        return json.loads(done.result)

    async def _execute(self, spec: ToolSpec, args: Mapping[str, Any], seq: int) -> Any:
        send = dict(args)
        if spec.idempotency_param is not None:
            send[spec.idempotency_param] = f"{self._run_id}:{seq}"
        attempts = 2 if spec.idempotency_param is not None else 1
        for attempt in range(attempts):
            try:
                result = await self._inner.call(spec.name, send)
            except ToolRejected as exc:
                if attempt > 0:
                    # An earlier attempt may have gone through, so "rejected" on the retry can
                    # be a duplicate-key refusal of a call that already happened.
                    self._journal.finish(self._run_id, seq, "unknown")
                    raise OutcomeUnknown(
                        f"{spec.name} was rejected on retry after an attempt with an unknown "
                        "outcome; a human must check"
                    ) from exc
                self._journal.finish(self._run_id, seq, "failed")
                raise
            except Exception as exc:
                if attempt + 1 < attempts:
                    continue
                self._journal.finish(self._run_id, seq, "unknown")
                raise OutcomeUnknown(
                    f"{spec.name} failed with {type(exc).__name__}; its outcome is unknown"
                ) from exc
            except BaseException:
                self._journal.finish(self._run_id, seq, "unknown")
                raise
            self._journal.finish(self._run_id, seq, "done", _dump(result))
            return result
        raise AssertionError("unreachable")  # pragma: no cover


def _dump(result: Any) -> str | None:
    try:
        return json.dumps(result, allow_nan=False)
    except (TypeError, ValueError):
        return None
