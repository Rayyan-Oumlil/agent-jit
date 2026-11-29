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

from agent_jit.branches import Discriminator, find_discriminator, split_index
from agent_jit.guards import Guard, synthesize
from agent_jit.ir import Refusal, Trace
from agent_jit.provenance import (
    Binding,
    FromStep,
    Param,
    Path,
    StepBinding,
    bind_arguments,
    extract,
    request_shape,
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
    # Requests with their parameter values masked, one per distinct form seen in the traces, and
    # whether the skill changes anything. The router runs a writing skill only for these shapes.
    request_shapes: tuple[str, ...] = ()
    has_writes: bool = True  # fail closed: a skill built without the flag is treated as writing


# --------------------------------------------------------------------------- validation


def _check_name(name: str, what: str) -> None:
    if not name.isidentifier() or keyword.iskeyword(name):
        raise Refusal(f"{what} {name!r} is not a usable identifier")
    if name in RESERVED_NAMES or name.startswith(("__", "GUARDS")) or _LOCAL_NAME.fullmatch(name):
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


def _guards_source(guards: Sequence[Guard], name: str = "GUARDS") -> str:
    if not guards:
        return f"{name} = ()"
    lines = [
        f"    Guard({g.step!r}, {g.path!r}, {g.kind!r}, {_literal(g.expected)})," for g in guards
    ]
    return f"{name} = (\n" + "\n".join(lines) + "\n)"


def _step_lines(
    bindings: Sequence[StepBinding],
    start: int = 0,
    stop: int | None = None,
    guards: str = "GUARDS",
    indent: str = "    ",
) -> list[str]:
    lines = []
    for i in range(start, len(bindings) if stop is None else stop):
        step = bindings[i]
        args = ", ".join(f"{k!r}: {_expr(b)}" for k, b in step.args.items())
        call = f"await ctx.call({i}, {step.tool!r}, {{{args}}}, {guards})"
        lines.append(f"{indent}s{i} = {call}")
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


def _return_line(segments: list[str | _Piece] | None, indent: str = "    ") -> str:
    if segments is None:
        return f"{indent}return None"
    if not segments:
        return f"{indent}return ''"
    parts = " + ".join(repr(s) if isinstance(s, str) else s.expr for s in segments)
    return f"{indent}return {parts}"


# --------------------------------------------------------------------------- public API


def _read_paths(bindings: Sequence[StepBinding]) -> dict[int, list[Path]]:
    """Output paths the compiled steps read, by producing step, so their guards can be made."""
    reads: dict[int, list[Path]] = {}
    for step in bindings:
        for binding in step.args.values():
            if isinstance(binding, FromStep):
                reads.setdefault(binding.step, []).append(binding.path)
    return reads


def _check_item_identity(
    reads: Mapping[int, Sequence[Path]], guards: Sequence[Guard], run_id: str
) -> None:
    """A value taken from a list item past the first is only safe if some field of that item is the
    same in every trace (an ``equals`` guard); otherwise a reordered list binds the wrong item."""
    for step, paths in reads.items():
        for path in paths:
            cut = max(
                (i for i, k in enumerate(path) if isinstance(k, int) and k != 0), default=None
            )
            if cut is None:
                continue
            item = tuple(path[: cut + 1])
            if not any(
                g.kind == "equals" and g.step == step and tuple(g.path[: len(item)]) == item
                for g in guards
            ):
                raise Refusal(
                    f"run {run_id}: step {step} item {list(item)!r} has no field that identifies "
                    "it across runs, so a reordered list could bind the wrong item"
                )


def _shapes(traces: Sequence[Trace], params: Sequence[Param]) -> set[str]:
    shapes = set()
    for i, trace in enumerate(traces):
        literals = [(p.name, p.texts[i]) for p in params if i < len(p.texts)]
        try:
            shapes.add(request_shape(trace.request, literals))
        except ValueError:
            continue  # overlapping spans: no shape, so such a skill is never routed to
    return shapes


def _dropped_steps(sliced: Sequence[Trace], original: Sequence[Trace]) -> bool:
    return any(s.steps != o.steps for s, o in zip(sliced, original, strict=True))


def _slice_all(traces: Sequence[Trace], keep_all: bool = False) -> list[Trace]:
    sliced = list(traces) if keep_all else [slice_trace(t) for t in traces]
    for original, trace in zip(traces, sliced, strict=True):
        if not trace.steps:
            raise Refusal(f"run {original.run_id} has no tool calls worth compiling")
        failed = next((s for s in trace.steps if not s.ok), None)
        if failed is not None:
            raise Refusal(f"run {original.run_id}: {failed.tool} failed; retries are not compiled")
    return sliced


def compile_skill(
    traces: Sequence[Trace],
    name: str,
    min_support: int = 2,
    specs: Sequence[ToolSpec] = (),
) -> CompiledSkill:
    """Compile ``traces`` of one request type into a skill, or raise ``Refusal`` saying why."""
    _check_traces(traces, name, min_support)
    sliced = _slice_all(traces)
    bindings = bind_arguments(sliced)
    segments = _build_template(sliced, bindings)
    if segments is None and _dropped_steps(sliced, traces):
        # The answer is not a copy of tool outputs, so the model will have to compute it from the
        # data of the run. A read the slice judged dead may be where that data came from: keep all.
        sliced = _slice_all(traces, keep_all=True)
        bindings = bind_arguments(sliced)
        segments = _build_template(sliced, bindings)
    reads = _read_paths(bindings)
    guards = synthesize(sliced, reads)
    _check_item_identity(reads, guards, sliced[0].run_id)
    params = _params(bindings)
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
        request_shapes=tuple(sorted(_shapes(sliced, params))),
        has_writes=any(s.effect != "read" for s in sliced[0].steps),
    )


def _test_source(disc: Discriminator, value: str | bool) -> str:
    read = f"ctx.get(s{disc.step}, {disc.path!r}, 'identity')"
    # `is` for booleans: 1 == True in Python, and a stray 1 must not select a branch.
    return f"{read} is {value!r}" if isinstance(value, bool) else f"{read} == {value!r}"


def _shared_prefix_guards(per_group: Sequence[Sequence[Guard]], split: int) -> tuple[Guard, ...]:
    """Prefix guards every group agrees on; per-group differences are the branch test."""
    return tuple(
        g for g in per_group[0] if g.step < split and all(g in other for other in per_group[1:])
    )


def compile_branched(
    groups: Sequence[Sequence[Trace]],
    name: str,
    min_support: int = 2,
    specs: Sequence[ToolSpec] = (),
) -> CompiledSkill:
    """Compile several families of traces into one skill that branches on a prefix value.

    Each group needs ``min_support`` traces. The groups must share parameters and the steps
    before the branch, and a value read in those steps must tell the groups apart; otherwise
    ``Refusal``. A value seen at run time that matches no group fails, running no branch step.
    """
    _check_name(name, "skill name")
    if len(groups) < 2:
        raise Refusal("branching needs at least two groups of traces")
    for group in groups:
        _check_traces(group, name, min_support)
    sliced = [_slice_all(g) for g in groups]
    disc = find_discriminator(sliced)
    if disc is None:
        raise Refusal("ambiguous: no single value in the shared steps tells the groups apart")
    keys = [tuple(s.tool for s in g[0].steps) for g in sliced]
    split = split_index(keys)
    if split is None:
        raise Refusal("ambiguous: the groups do not diverge")
    head = disc.step + 1  # steps up to and including the one that is read to choose a branch
    if any(step.effect != "read" for g in sliced for step in g[0].steps[:head]):
        raise Refusal("a write runs before the branch value is read")
    bound = [bind_arguments(g) for g in sliced]
    param_sets = [_params(b) for b in bound]
    if any(set(p) != set(param_sets[0]) for p in param_sets[1:]):
        raise Refusal("branches disagree on parameters")
    if any(b[:head] != bound[0][:head] for b in bound[1:]):
        raise Refusal("branches disagree on the shared steps")
    params = param_sets[0]
    per_group = [synthesize(g, _read_paths(b)) for g, b in zip(sliced, bound, strict=True)]
    for g, b, pg in zip(sliced, bound, per_group, strict=True):
        _check_item_identity(_read_paths(b), pg, g[0].run_id)
    group_shapes = [_shapes(g, p) for g, p in zip(sliced, param_sets, strict=True)]
    writes = any(s.effect != "read" for g in sliced for t in g for s in t.steps)
    if writes and any(shapes != group_shapes[0] for shapes in group_shapes[1:]):
        # The data picks the branch, the request picks the intent. If the groups are worded
        # differently, "Cancel order N" for a delivered order would run the refund branch.
        raise Refusal(
            "branches that write were learned from differently worded requests; the wording could "
            "disagree with the branch the data selects"
        )
    body = _step_lines(bound[0], 0, head, "GUARDS_P")
    templates: list[list[str | _Piece] | None] = []
    for k, (group, steps) in enumerate(zip(sliced, bound, strict=True)):
        test = _test_source(disc, disc.values[keys[k]])
        segments = _build_template(group, steps)
        templates.append(segments)
        body.append(f"    {'if' if k == 0 else 'elif'} {test}:")
        body.extend(_step_lines(steps, head, None, f"GUARDS_{k}", "        "))
        body.append(_return_line(segments, "        "))
    if any(t is None for t in templates) and _dropped_steps(
        [t for g in sliced for t in g], [t for g in groups for t in g]
    ):
        raise Refusal(
            "the answer is not fully templated and a read it may depend on was sliced away"
        )
    body.extend(["    ctx.fail('unknown branch value')", "    return None"])
    by_name = {s.name: s for s in specs}
    used = tuple(dict.fromkeys(t for key in keys for t in key))
    hashes = {t: schema_hash(by_name[t]) for t in used if t in by_name}
    guard_defs = [_guards_source(_shared_prefix_guards(per_group, head), "GUARDS_P")] + [
        _guards_source(pg, f"GUARDS_{k}") for k, pg in enumerate(per_group)
    ]
    signature = "ctx, *, " + ", ".join(p.name for p in params) if params else "ctx"
    source = (
        "from agent_jit.guards import Guard\n\n"
        + "\n\n".join(guard_defs)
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
        tools=used,
        has_template=all(t is not None for t in templates),
        example_request=groups[0][0].request,
        schema_hashes=hashes,
        request_shapes=tuple(sorted(set().union(*group_shapes))),
        has_writes=writes,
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


_GUARD_NAME = re.compile(r"GUARDS(_P|_[0-9]+)?")


def _is_ctx_method(node: ast.expr, method: str) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "ctx"
        and node.func.attr == method
    )


def _is_fail_call(node: ast.expr) -> bool:
    return (
        _is_ctx_method(node, "fail")
        and isinstance(node, ast.Call)
        and not node.keywords
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    )


def _check_test(test: ast.expr, names: set[str]) -> None:
    ok = (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and len(test.comparators) == 1
        and _is_ctx_method(test.left, "get")
        and isinstance(test.comparators[0], ast.Constant)
        and (
            (isinstance(test.ops[0], ast.Eq) and isinstance(test.comparators[0].value, str))
            or (isinstance(test.ops[0], ast.Is) and isinstance(test.comparators[0].value, bool))
        )
    )
    if not ok or not isinstance(test, ast.Compare):
        raise ValueError("this condition is not allowed")
    _check_expr(test.left, names)


def _check_if(node: ast.If, names: set[str]) -> None:
    _check_test(node.test, names)
    _check_body(node.body, set(names))
    if node.orelse:
        if len(node.orelse) != 1 or not isinstance(node.orelse[0], ast.If):
            raise ValueError("else blocks are not allowed")
        _check_if(node.orelse[0], names)


def _check_body(body: Sequence[ast.stmt], names: set[str]) -> None:
    for stmt in body:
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
        elif isinstance(stmt, ast.If):
            _check_if(stmt, names)
        elif isinstance(stmt, ast.Expr) and _is_fail_call(stmt.value):
            continue
        else:
            raise ValueError(f"{type(stmt).__name__} is not allowed")


def _check_function(fn: ast.AsyncFunctionDef, guard_names: set[str]) -> None:
    if fn.decorator_list or fn.returns is not None or getattr(fn, "type_params", None):
        raise ValueError("decorators, annotations and type parameters are not allowed")
    a = fn.args
    if any(x.annotation is not None for x in [*a.args, *a.kwonlyargs]):
        raise ValueError("annotations are not allowed")
    plain = [x.arg for x in a.args]
    if plain != ["ctx"] or a.posonlyargs or a.vararg or a.kwarg or a.defaults:
        raise ValueError("run must take ctx and keyword-only parameters")
    if any(d is not None for d in a.kw_defaults):
        raise ValueError("defaults are not allowed")
    names = {"ctx", "GUARDS", "Guard", "str", *guard_names, *(x.arg for x in a.kwonlyargs)}
    _check_body(fn.body, names)


def validate_source(source: str) -> None:
    """Raise ``ValueError`` unless ``source`` has exactly the shape the compiler emits."""
    tree = ast.parse(source)
    functions = 0
    guard_names: set[str] = set()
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
            targets = [getattr(t, "id", None) for t in node.targets]
            target = targets[0] if len(targets) == 1 else None
            if target != "SCHEMA_HASHES" and not (
                isinstance(target, str) and _GUARD_NAME.fullmatch(target)
            ):
                raise ValueError("only GUARDS and SCHEMA_HASHES may be assigned at module level")
            _check_expr(node.value, {"Guard"})
            if isinstance(target, str) and target != "SCHEMA_HASHES":
                guard_names.add(target)
        elif isinstance(node, ast.AsyncFunctionDef) and node.name == "run":
            functions += 1
            _check_function(node, guard_names)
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
