"""Frozen types and exceptions shared by every module."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

Effect = Literal["read", "write", "irreversible"]


class ToolRejected(Exception):
    """A tool refused the call; nothing happened, so the call may be retried."""


class OutcomeUnknown(Exception):
    """A mutating call may or may not have happened; a human must check."""


class Refusal(Exception):
    """The compiler declined to compile; the message says why."""


@dataclass(frozen=True)
class ToolCallReq:
    id: str
    name: str
    args: Mapping[str, Any]


@dataclass(frozen=True)
class Message:
    role: Literal["user", "assistant", "tool"]
    content: str
    tool_calls: tuple[ToolCallReq, ...] = ()
    tool_call_id: str | None = None


@dataclass(frozen=True)
class Reply:
    content: str
    tool_calls: tuple[ToolCallReq, ...] = ()
    tokens: int = 0


@dataclass(frozen=True)
class TraceStep:
    index: int
    tool: str
    args: Mapping[str, Any]
    result: Any
    effect: Effect
    ok: bool


@dataclass(frozen=True)
class Trace:
    run_id: str
    request: str
    steps: tuple[TraceStep, ...]
    answer: str
    tokens: int
    success: bool | None
    schemas: Mapping[str, str] = field(default_factory=dict)
