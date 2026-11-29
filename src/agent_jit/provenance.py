"""Argument binding: where did each tool argument come from?

For every argument of every step, in order of preference: a value found in the request (a skill
parameter), a value found in an earlier successful tool output (a data dependency), or a value
equal in every trace (a constant). A binding must reproduce the argument in *every* trace;
anything else raises ``Refusal``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from agent_jit.ir import Effect, Refusal, Trace, TraceStep

MIN_REQUEST_MATCH = 3
_ISO_DATETIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}([T ].*)?", re.DOTALL)
_INTEGER = re.compile(r"-?[0-9]+")

Kind = Literal["str", "int", "float"]
Path = tuple[str | int, ...]


@dataclass(frozen=True)
class Param:
    name: str
    kind: Kind
    transform: str = "identity"
    # The request text this parameter was found in, per trace (for the request shapes). Not part
    # of the parameter's identity.
    texts: tuple[str, ...] = field(default=(), compare=False)


@dataclass(frozen=True)
class FromStep:
    step: int
    path: Path
    transform: str = "identity"


@dataclass(frozen=True)
class Const:
    value: Any


Binding = Param | FromStep | Const


@dataclass(frozen=True)
class StepBinding:
    tool: str
    effect: Effect
    args: Mapping[str, Binding]


def _is_number(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def _to_int(v: Any) -> int:
    if isinstance(v, bool) or not isinstance(v, int | str):
        raise TypeError(f"to_int cannot convert {type(v).__name__}")
    if isinstance(v, str) and not _INTEGER.fullmatch(v):
        raise ValueError(f"not an integer: {v!r}")
    return int(v)


def _to_float(v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, int | float | str):
        raise TypeError(f"to_float cannot convert {type(v).__name__}")
    out = float(v)
    if not math.isfinite(out):
        raise ValueError(f"not a finite number: {v!r}")
    return out


def _to_str(v: Any) -> str:
    if isinstance(v, bool) or not isinstance(v, str | int | float):
        raise TypeError(f"to_str cannot convert {type(v).__name__}")
    return str(v)


def _need_str(v: Any, name: str) -> str:
    if not isinstance(v, str):
        raise TypeError(f"{name} needs a string, got {type(v).__name__}")
    return v


def _iso_date(v: Any) -> str:
    text = _need_str(v, "iso_date")
    if not _ISO_DATETIME.fullmatch(text):
        raise ValueError(f"not an ISO date or datetime: {text!r}")
    return text[:10]


TRANSFORMS: Mapping[str, Callable[[Any], Any]] = {
    "identity": lambda v: v,
    "to_int": _to_int,
    "to_float": _to_float,
    "to_str": _to_str,
    "strip": lambda v: _need_str(v, "strip").strip(),
    "lower": lambda v: _need_str(v, "lower").lower(),
    "upper": lambda v: _need_str(v, "upper").upper(),
    "iso_date": _iso_date,
}


_PREFIX_TRANSFORM = "removeprefix:"


def get_transform(name: str) -> Callable[[Any], Any]:
    """A transform by name; ``removeprefix:<P>`` strips the exact prefix ``<P>`` from a string."""
    if name in TRANSFORMS:
        return TRANSFORMS[name]
    if name.startswith(_PREFIX_TRANSFORM):
        prefix = name[len(_PREFIX_TRANSFORM) :]

        def remove(value: Any) -> str:
            text = _need_str(value, "removeprefix")
            if not text.startswith(prefix):
                raise ValueError(f"{text!r} does not start with {prefix!r}")
            return text[len(prefix) :]

        return remove
    raise KeyError(f"unknown transform: {name}")


def extract(value: Any, path: Path) -> Any:
    """Follow ``path`` into nested dicts and lists; a missing step raises ``LookupError``."""
    current = value
    for key in path:
        if isinstance(key, int) and not isinstance(key, bool):
            if not isinstance(current, list) or not 0 <= key < len(current):
                raise LookupError(f"missing path {path!r}")
            current = current[key]
        else:
            if not isinstance(current, dict) or key not in current:
                raise LookupError(f"missing path {path!r}")
            current = current[key]
    return current


def _walk(value: Any, path: Path = ()) -> Iterator[tuple[Path, Any]]:
    yield path, value
    if isinstance(value, dict):
        for k, v in value.items():
            yield from _walk(v, (*path, k))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from _walk(v, (*path, i))


def strict_eq(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(strict_eq(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(strict_eq(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def _inside_a_number(request: str, start: int, end: int, needle: str) -> bool:
    """True when digits of ``needle`` are only part of a bigger number: a sign in front, or a
    decimal or group separator joining it to more digits."""
    if needle[0].isdigit() and start > 0:
        before = request[start - 1]
        if before in "+-":
            return True
        if before in ".," and start > 1 and request[start - 2].isdigit():
            return True
    if needle[-1].isdigit() and end < len(request):
        after = request[end]
        if after in ".," and end + 1 < len(request) and request[end + 1].isdigit():
            return True
    return False


def request_shape(request: str, literals: Sequence[tuple[str, str]]) -> str:
    """The request with each parameter's text replaced by ``{name}``, case and spacing folded.

    ``literals`` pairs a parameter name with the exact text it was found in. Two requests with the
    same shape differ only in their parameter values."""
    spans = []
    for name, literal in literals:
        span = _locate(request, literal, False)
        if span is not None:
            spans.append((span, name))
    ordered = sorted(spans)
    if any(prev[0][1] > nxt[0][0] for prev, nxt in zip(ordered, ordered[1:], strict=False)):
        raise ValueError("parameter spans overlap")
    shaped = request
    for (start, end), name in reversed(ordered):
        shaped = shaped[:start] + "{" + name + "}" + shaped[end:]
    # Punctuation and spacing do not change what is being asked; words do.
    return " ".join(re.sub(r"[^\w{}]+", " ", shaped.casefold()).split())


def literal_fits(texts: Sequence[str], literal: str) -> bool:
    """True when ``literal`` looks like the texts the parameter was learned from.

    It must have the number of words of one of them and use only their kinds of characters:
    letters and digits only if some learned text had them, and only the punctuation and spaces
    they contained. An id learned as digits cannot become ``9001;cancel-order-5555``."""
    if not texts or len(literal.split()) not in {len(t.split()) for t in texts}:
        return False
    letters = any(c.isalpha() for t in texts for c in t)
    digits = any(c.isdigit() for t in texts for c in t)
    others = {c for t in texts for c in t if not c.isalnum()}
    return all(
        (c.isalpha() and letters) or (c.isdigit() and digits) or c in others for c in literal
    )


def find_in_request(request: str, needle: str, ignore_case: bool) -> str | None:
    """First occurrence of ``needle`` bounded by non-alphanumerics; returns the request's text."""
    span = _locate(request, needle, ignore_case)
    return None if span is None else request[span[0] : span[1]]


def _locate(request: str, needle: str, ignore_case: bool) -> tuple[int, int] | None:
    if len(needle) < MIN_REQUEST_MATCH:
        return None
    haystack = request.lower() if ignore_case else request
    if len(haystack) != len(request):
        return None
    if ignore_case:
        needle = needle.lower()
    start = haystack.find(needle)
    while start != -1:
        end = start + len(needle)
        left_ok = start == 0 or not request[start - 1].isalnum()
        right_ok = end == len(request) or not request[end].isalnum()
        if left_ok and right_ok and not _inside_a_number(request, start, end, needle):
            return start, end
        start = haystack.find(needle, start + 1)
    return None


def _request_options(value: Any) -> list[tuple[str, Kind, str, bool]]:
    """(transform, kind, needle, ignore_case) ways a scalar might appear in the request."""
    if isinstance(value, str):
        options: list[tuple[str, Kind, str, bool]] = [("identity", "str", value, False)]
        if value == value.lower():
            options.append(("lower", "str", value, True))
        if value == value.upper():
            options.append(("upper", "str", value, True))
        return options
    if isinstance(value, int) and not isinstance(value, bool):
        return [("to_int", "int", str(value), False)]
    if isinstance(value, float):
        return [("to_float", "float", repr(value), False)]
    return []


class _ParamTable:
    """Hands out parameters; the same request text and transform reuses one parameter."""

    def __init__(self) -> None:
        self._by_key: dict[tuple[str, str, tuple[str, ...]], Param] = {}
        self._names: set[str] = set()

    def get(self, name: str, kind: Kind, transform: str, texts: tuple[str, ...]) -> Param:
        key = (kind, transform, texts)
        if key in self._by_key:
            return self._by_key[key]
        unique, n = name, 1
        while unique in self._names:
            n += 1
            unique = f"{name}_{n}"
        param = Param(unique, kind, transform, texts)
        self._by_key[key] = param
        self._names.add(unique)
        return param


_REQUEST_PREFIX = r"[A-Za-z]{1,8}[-_#]"


def _bind_prefixed(
    name: str, values: Sequence[Any], traces: Sequence[Trace], table: _ParamTable
) -> Param | None:
    """A request token like ``ORD-8821`` for the argument ``8821``, with one prefix throughout."""
    if not all(isinstance(v, str) and len(v) >= MIN_REQUEST_MATCH for v in values):
        return None
    prefixes: set[str] = set()
    tokens: list[str] = []
    for trace, value in zip(traces, values, strict=True):
        pattern = rf"(?<![A-Za-z0-9])({_REQUEST_PREFIX}){re.escape(value)}(?![A-Za-z0-9])"
        match = re.search(pattern, trace.request)
        if match is None:
            return None
        token = match.group(1) + value
        if find_in_request(trace.request, token, False) is None:
            return None
        prefixes.add(match.group(1))
        tokens.append(token)
    if len(prefixes) != 1:
        return None
    return table.get(name, "str", f"{_PREFIX_TRANSFORM}{prefixes.pop()}", tuple(tokens))


def _bind_request(
    name: str, values: Sequence[Any], traces: Sequence[Trace], table: _ParamTable
) -> Param | None:
    if not all(type(v) is type(values[0]) for v in values):
        return None
    for transform, kind, _, ignore_case in _request_options(values[0]):
        texts: list[str] = []
        for trace, value in zip(traces, values, strict=True):
            needle = next(n for t, _, n, _ in _request_options(value) if t == transform)
            found = find_in_request(trace.request, needle, ignore_case)
            if found is None:
                break
            texts.append(found)
        else:
            return table.get(name, kind, transform, tuple(texts))
    return _bind_prefixed(name, values, traces, table)


def _holds(
    j: int,
    path: Path,
    fn: Callable[[Any], Any],
    values: Sequence[Any],
    traces: Sequence[Trace],
) -> bool:
    node_types: set[type] = set()
    for trace, value in zip(traces, values, strict=True):
        step = trace.steps[j]
        if not step.ok:
            return False
        try:
            node = extract(step.result, path)
            produced = fn(node)
        except (LookupError, TypeError, ValueError):
            return False
        node_types.add(type(node))
        if not strict_eq(produced, value):
            return False
    # Guards are type-based; a source whose type varies across traces cannot be guarded.
    return len(node_types) == 1


def _bind_output(
    index: int, values: Sequence[Any], traces: Sequence[Trace], later_items: bool
) -> list[FromStep]:
    """Every distinct earlier output location that reproduces ``values`` in all traces.

    A location inside a list item past the first is offered only when ``later_items`` is set."""
    found: list[FromStep] = []
    for j in range(index):
        if not traces[0].steps[j].ok:
            continue
        for path, _ in _walk(traces[0].steps[j].result):
            if not later_items and any(isinstance(k, int) and k != 0 for k in path):
                continue
            for transform, fn in TRANSFORMS.items():
                if _holds(j, path, fn, values, traces):
                    found.append(FromStep(j, path, transform))
                    break  # one entry per location
    # Prefer a source that needs no list position past the first: the guards cover those natively.
    found.sort(key=lambda f: any(isinstance(k, int) and k != 0 for k in f.path))
    return found


def _is_echo(
    dep: FromStep,
    param: Param,
    values: Sequence[Any],
    traces: Sequence[Trace],
    bound: Sequence[StepBinding],
) -> bool:
    """True when the output is a copy of an argument of its own step bound to the same request
    value, so request and output cannot disagree."""
    return any(
        binding == param
        and all(
            strict_eq(trace.steps[dep.step].args[arg_name], value)
            and strict_eq(extract(trace.steps[dep.step].result, dep.path), value)
            for trace, value in zip(traces, values, strict=True)
        )
        for arg_name, binding in bound[dep.step].args.items()
    )


def _bind_one(
    index: int,
    step: TraceStep,
    name: str,
    values: list[Any],
    traces: Sequence[Trace],
    table: _ParamTable,
    bound: Sequence[StepBinding],
) -> Binding | None:
    writes = step.effect != "read"
    param: Param | None = None
    if all(isinstance(v, str) or _is_number(v) for v in values):
        param = _bind_request(name, values, traces, table)
    deps: list[FromStep] = []
    if not any(v is None or isinstance(v, bool) for v in values):
        # A write's argument is never taken from a later list item: the likeliest coincidence to
        # bind and the costliest to get wrong. A read may be, because its item is guarded.
        deps = _bind_output(index, values, traces, later_items=not writes)
    if param is not None:
        # A user-typed value must not silently replace one the tools produced when a write is at
        # stake. An echo of the producing step's own input is harmless.
        clash = next((d for d in deps if not _is_echo(d, param, values, traces, bound)), None)
        if writes and clash is not None:
            raise Refusal(
                f"{step.tool}.{name}: ambiguous source, both the request and the output of "
                f"step {clash.step} reproduce it"
            )
        return param
    if deps:
        if writes and len(deps) > 1:
            places = ", ".join(f"step {d.step} {d.path!r}" for d in deps)
            raise Refusal(f"{step.tool}.{name}: ambiguous output source ({places})")
        return deps[0]
    if len(traces) >= 2 and all(strict_eq(values[0], v) for v in values[1:]):
        if writes and all(_is_number(v) for v in values):
            raise Refusal(
                f"{step.tool}.{name}: a numeric constant on a write may be a computed value, "
                "so it is not compiled as a fixed one"
            )
        return Const(values[0])
    return None


def bind_arguments(traces: Sequence[Trace]) -> tuple[StepBinding, ...]:
    if not traces:
        raise Refusal("no traces to bind")
    first = traces[0]
    sequence = tuple(s.tool for s in first.steps)
    for t in traces[1:]:
        if tuple(s.tool for s in t.steps) != sequence:
            raise Refusal(f"tool sequence differs in run {t.run_id}")
    table = _ParamTable()
    bound: list[StepBinding] = []
    for i, step0 in enumerate(first.steps):
        steps = [t.steps[i] for t in traces]
        if any(s.effect != step0.effect for s in steps):
            raise Refusal(f"{step0.tool}: effect differs across traces")
        if any(set(s.args) != set(step0.args) for s in steps):
            raise Refusal(f"{step0.tool}: argument names differ across traces")
        args: dict[str, Binding] = {}
        for name in step0.args:
            values = [s.args[name] for s in steps]
            binding = _bind_one(i, step0, name, values, traces, table, bound)
            if binding is None:
                raise Refusal(
                    f"{step0.tool}.{name}: value is not traceable to the request, an earlier "
                    "tool output, or a constant seen in at least two traces"
                )
            args[name] = binding
        bound.append(StepBinding(step0.tool, step0.effect, args))
    return tuple(bound)
