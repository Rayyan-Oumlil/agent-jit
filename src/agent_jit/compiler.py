"""Compile successful traces into guarded, readable Python source.

Every trace or tool value reaches the generated source only through ``repr()`` of a validated
literal, and ``load_skill`` re-checks the source against a whitelist before running it, so tool
output can never become executable code.
"""

from __future__ import annotations

import ast
import builtins
import keyword
import math
import re
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from agent_jit.guards import Guard, synthesize
from agent_jit.ir import Refusal, Trace
from agent_jit.provenance import (
    Binding,
    FromStep,
    Param,
    StepBinding,
    bind_arguments,
    extract,
)
from agent_jit.slicer import slice_trace
from agent_jit.tools import ToolSpec, schema_hash

RESERVED_NAMES = frozenset({"ctx", "GUARDS", "Guard", "str", "run"})
_LOCAL_NAME = re.compile(r"s[0-9]+")
_MIN_TEMPLATE_TEXT = 3


@dataclass(frozen=True)
class CompiledSkill:
    name: str
    params: tuple[Param, ...]
    source: str
    tools: tuple[str, ...]
    has_template: bool
    example_request: str
    schema_hashes: Mapping[str, str] = field(default_factory=dict)


# --------------------------------------------------------------------------- validation


def _check_name(name: str, what: str) -> None:
    if not name.isidentifier() or keyword.iskeyword(name):
        raise Refusal(f"{what} {name!r} is not a usable identifier")
    if name in RESERVED_NAMES or name.startswith("__") or _LOCAL_NAME.fullmatch(name):
        raise Refusal(f"{what} {name!r} is reserved")


def _check_traces(traces: Sequence[Trace], name: str, min_support: int) -> None:
    _check_name(name, "skill name")
    if len(traces) < min_support:
        raise Refusal(f"need at least {min_support} traces, got {len(traces)}")
    for trace in traces:
        if trace.success is not True:
            raise Refusal(f"run {trace.run_id} is not a confirmed success")
        for step in trace.steps:
            if step.effect == "irreversible":
                raise Refusal(f"{step.tool} is irreversible and is never compiled")


def _literal(value: Any) -> str:
    """``repr`` of a JSON-like literal; anything else is refused."""
    if value is None or isinstance(value, bool | int | str):
        return repr(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise Refusal("a non-finite float cannot be compiled")
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(_literal(v) for v in value) + "]"
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise Refusal("a dict constant with non-string keys cannot be compiled")
        return "{" + ", ".join(f"{k!r}: {_literal(v)}" for k, v in value.items()) + "}"
    raise Refusal(f"a constant of type {type(value).__name__} cannot be compiled")


# --------------------------------------------------------------------------- code generation


def _expr(binding: Binding) -> str:
    if isinstance(binding, Param):
        if binding.transform == "identity":
            return binding.name
        return f"ctx.get({binding.name}, (), {binding.transform!r})"
    if isinstance(binding, FromStep):
        return f"ctx.get(s{binding.step}, {binding.path!r}, {binding.transform!r})"
    return _literal(binding.value)


def _params(bindings: Sequence[StepBinding]) -> tuple[Param, ...]:
    seen: dict[str, Param] = {}
    for step in bindings:
        for binding in step.args.values():
            if isinstance(binding, Param):
                _check_name(binding.name, "parameter name")
                seen.setdefault(binding.name, binding)
    return tuple(seen.values())


def _guards_source(guards: Sequence[Guard]) -> str:
    if not guards:
        return "GUARDS = ()"
    lines = [
        f"    Guard({g.step!r}, {g.path!r}, {g.kind!r}, {_literal(g.expected)})," for g in guards
    ]
    return "GUARDS = (\n" + "\n".join(lines) + "\n)"


def _step_lines(bindings: Sequence[StepBinding]) -> list[str]:
    lines = []
    for i, step in enumerate(bindings):
        args = ", ".join(f"{k!r}: {_expr(b)}" for k, b in step.args.items())
        lines.append(f"    s{i} = await ctx.call({i}, {step.tool!r}, {{{args}}}, GUARDS)")
    return lines


# --------------------------------------------------------------------------- answer template


@dataclass(frozen=True)
class _Piece:
    texts: tuple[str, ...]  # the text this expression produced in each trace
    expr: str


def _is_numeric(text: str) -> bool:
    return re.fullmatch(r"-?[0-9]+(\.[0-9]+)?", text) is not None


def _eligible(texts: tuple[str, ...]) -> bool:
    return all(_is_numeric(t) or len(t) >= _MIN_TEMPLATE_TEXT for t in texts)


def _leaves(
    value: Any, path: tuple[str | int, ...] = ()
) -> Iterator[tuple[tuple[str | int, ...], Any]]:
    if isinstance(value, dict):
        for k, v in value.items():
            yield from _leaves(v, (*path, k))
    elif isinstance(value, list):
        if value:
            yield from _leaves(value[0], (*path, 0))
    elif value is not None and not isinstance(value, bool):
        yield path, value


def _candidate_pieces(sliced: Sequence[Trace], bindings: Sequence[StepBinding]) -> list[_Piece]:
    ordered: list[_Piece] = []
    for kind in (Param, FromStep):
        for i, step in enumerate(bindings):
            for name, binding in step.args.items():
                if isinstance(binding, kind):
                    texts = tuple(str(t.steps[i].args[name]) for t in sliced)
                    ordered.append(_Piece(texts, f"str({_expr(binding)})"))
    for j, traced in enumerate(sliced[0].steps):
        for path, _ in _leaves(traced.result):
            try:
                texts = tuple(str(extract(t.steps[j].result, path)) for t in sliced)
            except LookupError:
                continue
            if len(set(texts)) > 1:
                ordered.append(_Piece(texts, f"str(ctx.get(s{j}, {path!r}, 'identity'))"))
    unique: dict[tuple[str, ...], _Piece] = {}
    for piece in ordered:
        if _eligible(piece.texts):
            unique.setdefault(piece.texts, piece)
    return list(unique.values())


def _occurrences(answer: str, piece: _Piece) -> Iterator[tuple[int, int, _Piece]]:
    needle = piece.texts[0]
    start = answer.find(needle)
    while start != -1:
        end = start + len(needle)
        if (start == 0 or not answer[start - 1].isalnum()) and (
            end == len(answer) or not answer[end].isalnum()
        ):
            yield start, end, piece
        start = answer.find(needle, start + 1)


def _build_template(
    sliced: Sequence[Trace], bindings: Sequence[StepBinding]
) -> list[str | _Piece] | None:
    answer = sliced[0].answer
    found = [o for p in _candidate_pieces(sliced, bindings) for o in _occurrences(answer, p)]
    found.sort(key=lambda o: (-(o[1] - o[0]), o[0]))
    chosen: list[tuple[int, int, _Piece]] = []
    for start, end, piece in found:
        if all(end <= s or start >= e for s, e, _ in chosen):
            chosen.append((start, end, piece))
    chosen.sort()
    segments: list[str | _Piece] = []
    cursor = 0
    for start, end, piece in chosen:
        if start > cursor:
            segments.append(answer[cursor:start])
        segments.append(piece)
        cursor = end
    if cursor < len(answer):
        segments.append(answer[cursor:])
    for k, trace in enumerate(sliced):
        rendered = "".join(s if isinstance(s, str) else s.texts[k] for s in segments)
        if rendered != trace.answer:
            return None
    return segments


def _return_line(segments: list[str | _Piece] | None) -> str:
    if segments is None:
        return "    return None"
    if not segments:
        return "    return ''"
    return "    return " + " + ".join(repr(s) if isinstance(s, str) else s.expr for s in segments)


# --------------------------------------------------------------------------- public API


def compile_skill(
    traces: Sequence[Trace],
    name: str,
    min_support: int = 2,
    specs: Sequence[ToolSpec] = (),
) -> CompiledSkill:
    """Compile ``traces`` of one request type into a skill, or raise ``Refusal`` saying why."""
    _check_traces(traces, name, min_support)
    sliced = [slice_trace(t) for t in traces]
    for original, trace in zip(traces, sliced, strict=True):
        if not trace.steps:
            raise Refusal(f"run {original.run_id} has no tool calls worth compiling")
        failed = next((s for s in trace.steps if not s.ok), None)
        if failed is not None:
            raise Refusal(f"run {original.run_id}: {failed.tool} failed; retries are not compiled")
    bindings = bind_arguments(sliced)
    guards = synthesize(sliced)
    params = _params(bindings)
    segments = _build_template(sliced, bindings)
    signature = "ctx, *, " + ", ".join(p.name for p in params) if params else "ctx"
    body = [*_step_lines(bindings), _return_line(segments)]
    by_name = {s.name: s for s in specs}
    used = tuple(dict.fromkeys(step.tool for step in sliced[0].steps))
    hashes = {t: schema_hash(by_name[t]) for t in used if t in by_name}
    source = (
        "from agent_jit.guards import Guard\n\n"
        + _guards_source(guards)
        + f"\n\nSCHEMA_HASHES = {_literal(hashes)}"
        + f"\n\n\nasync def run({signature}):\n"
        + "\n".join(body)
        + "\n"
    )
    try:
        validate_source(source)
    except (ValueError, SyntaxError) as exc:
        raise Refusal(f"generated source was rejected by validation: {exc}") from exc
    return CompiledSkill(
        name=name,
        params=params,
        source=source,
        tools=tuple(s.tool for s in sliced[0].steps),
        has_template=segments is not None,
        example_request=traces[0].request,
        schema_hashes=hashes,
    )


# --------------------------------------------------------------------------- loading


_ALLOWED_CALLS = frozenset({"Guard", "str"})
_ALLOWED_CTX_METHODS = frozenset({"call", "get"})


def _check_expr(node: ast.AST, names: set[str]) -> None:
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, str | int | float | bool | type(None)):
            raise ValueError(f"constant of type {type(node.value).__name__} is not allowed")
    elif isinstance(node, ast.Name):
        if node.id not in names or not isinstance(node.ctx, ast.Load):
            raise ValueError(f"name {node.id!r} is not allowed")
    elif isinstance(node, ast.Tuple | ast.List):
        for item in node.elts:
            _check_expr(item, names)
    elif isinstance(node, ast.Dict):
        items: list[ast.expr | None] = [*node.keys, *node.values]
        for entry in items:
            if entry is None:
                raise ValueError("dict unpacking is not allowed")
            _check_expr(entry, names)
    elif isinstance(node, ast.UnaryOp):
        operand = node.operand
        negative_number = (
            isinstance(node.op, ast.USub)
            and isinstance(operand, ast.Constant)
            and isinstance(operand.value, int | float)
            and not isinstance(operand.value, bool)
        )
        if not negative_number:
            raise ValueError("this unary operation is not allowed")
    elif isinstance(node, ast.BinOp):
        if not isinstance(node.op, ast.Add):
            raise ValueError("only + is allowed")
        _check_expr(node.left, names)
        _check_expr(node.right, names)
    elif isinstance(node, ast.Await):
        _check_expr(node.value, names)
    elif isinstance(node, ast.Call):
        _check_call(node, names)
    else:
        raise ValueError(f"{type(node).__name__} is not allowed")


def _check_call(node: ast.Call, names: set[str]) -> None:
    func = node.func
    allowed = (isinstance(func, ast.Name) and func.id in _ALLOWED_CALLS) or (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == "ctx"
        and func.attr in _ALLOWED_CTX_METHODS
    )
    if not allowed or node.keywords:
        raise ValueError("this call is not allowed")
    for arg in node.args:
        _check_expr(arg, names)


def _check_function(fn: ast.AsyncFunctionDef) -> None:
    a = fn.args
    plain = [x.arg for x in a.args]
    if plain != ["ctx"] or a.posonlyargs or a.vararg or a.kwarg or a.defaults:
        raise ValueError("run must take ctx and keyword-only parameters")
    if any(d is not None for d in a.kw_defaults):
        raise ValueError("defaults are not allowed")
    names = {"ctx", "GUARDS", "Guard", "str", *(x.arg for x in a.kwonlyargs)}
    for stmt in fn.body:
        if isinstance(stmt, ast.Assign):
            targets = stmt.targets
            if len(targets) != 1 or not isinstance(targets[0], ast.Name):
                raise ValueError("assignment target is not allowed")
            if not _LOCAL_NAME.fullmatch(targets[0].id):
                raise ValueError(f"local {targets[0].id!r} is not allowed")
            _check_expr(stmt.value, names)
            names.add(targets[0].id)
        elif isinstance(stmt, ast.Return) and stmt.value is not None:
            _check_expr(stmt.value, names)
        else:
            raise ValueError(f"{type(stmt).__name__} is not allowed")


def validate_source(source: str) -> None:
    """Raise ``ValueError`` unless ``source`` has exactly the shape the compiler emits."""
    tree = ast.parse(source)
    functions = 0
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            ok = (
                node.module == "agent_jit.guards"
                and node.level == 0
                and [a.name for a in node.names] == ["Guard"]
                and node.names[0].asname is None
            )
            if not ok:
                raise ValueError("this import is not allowed")
        elif isinstance(node, ast.Assign):
            if [getattr(t, "id", None) for t in node.targets] not in (
                ["GUARDS"],
                ["SCHEMA_HASHES"],
            ):
                raise ValueError("only GUARDS and SCHEMA_HASHES may be assigned at module level")
            _check_expr(node.value, {"Guard"})
        elif isinstance(node, ast.AsyncFunctionDef) and node.name == "run":
            functions += 1
            _check_function(node)
        else:
            raise ValueError(f"{type(node).__name__} is not allowed at module level")
    if functions != 1:
        raise ValueError("exactly one run function is required")


def skill_is_current(skill: CompiledSkill, specs: Sequence[ToolSpec]) -> bool:
    """True when every tool the skill uses still has the schema it was compiled against."""
    current = {s.name: schema_hash(s) for s in specs}
    return bool(skill.schema_hashes) and all(
        skill.schema_hashes.get(tool) == current.get(tool) for tool in skill.tools
    )


def load_skill(skill: CompiledSkill) -> Callable[..., Awaitable[str | None]]:
    """Validate and load a skill's ``run`` coroutine function."""
    validate_source(skill.source)
    namespace: dict[str, Any] = {
        "__builtins__": {"__import__": builtins.__import__, "str": str},
    }
    exec(compile(skill.source, f"<skill {skill.name}>", "exec"), namespace)
    run: Callable[..., Awaitable[str | None]] = namespace["run"]
    return run
