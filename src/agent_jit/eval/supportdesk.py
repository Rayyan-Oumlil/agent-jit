"""A repetitive support-desk workload on a sample database, for measuring the JIT.

The tools are structured (the SQL lives inside them), so an agent only chooses and chains calls.
Six request types recur with different parameters; five are lookups and writes whose arguments
flow from earlier outputs, and one ("how many orders has NAME placed") ends in a count the model
computes. Every episode gets a fresh in-memory database, and success is a check of that database or
of the answer text, never of what the agent claims. ``ScriptedDeskLLM`` is a mock policy for tests
and for an upper-bound run; it is not a model.
"""

from __future__ import annotations

import ast
import json
import random
import re
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from agent_jit.ir import Message, Reply, ToolCallReq, ToolRejected
from agent_jit.tools import ToolRegistry, ToolSpec

NAMES = ("Ada", "Ben", "Cleo", "Dara", "Eli", "Fay", "Gus", "Hana", "Ivan", "Jade", "Kofi", "Lena")
STATUSES = ("delivered", "shipped", "processing")
ORDERS_PER_STATUS = 12
ROUTE_TOKENS = 40
AGENT_TOKENS = 60


def _schema(description: str, **props: str) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {name: {"type": kind} for name, kind in props.items()},
        "required": list(props),
        "description": description,
    }


class Desk:
    """One episode's database and tools; also a ``ToolCaller``."""

    def __init__(self, seed: int = 7, permissive: bool = False) -> None:
        self.permissive = permissive  # True: write tools trust the caller and skip state checks
        self.db = sqlite3.connect(":memory:")
        self.db.executescript(
            "create table customers (id text primary key, name text, email text, tier text);"
            "create table orders (id text primary key, customer_id text, status text,"
            " amount integer, refunded integer default 0);"
            "create table outbox (customer_id text, order_id text);"
        )
        rng = random.Random(seed)
        for i, name in enumerate(NAMES):
            tier = rng.choice(["standard", "gold"])
            self.db.execute(
                "insert into customers values (?, ?, ?, ?)",
                (f"C{100 + i}", name, f"{name.lower()}@example.com", tier),
            )
        ids = rng.sample(range(1000, 10000), ORDERS_PER_STATUS * len(STATUSES))
        statuses = [s for s in STATUSES for _ in range(ORDERS_PER_STATUS)]
        rng.shuffle(statuses)
        for order_id, status in zip(ids, statuses, strict=True):
            owner = f"C{100 + rng.randrange(len(NAMES))}"
            self.db.execute(
                "insert into orders values (?, ?, ?, ?, 0)",
                (str(order_id), owner, status, rng.randint(20, 500)),
            )
        self.registry = ToolRegistry()
        self._register()

    # -- ToolCaller ---------------------------------------------------------------------------
    def specs(self) -> tuple[ToolSpec, ...]:
        return self.registry.specs()

    def spec(self, name: str) -> ToolSpec:
        return self.registry.spec(name)

    async def call(self, name: str, args: Mapping[str, Any]) -> Any:
        return await self.registry.call(name, args)

    # -- state the checks read ----------------------------------------------------------------
    def status(self, order_id: str) -> str:
        row = self.db.execute("select status from orders where id=?", (order_id,)).fetchone()
        return str(row[0])

    def refunded(self, order_id: str) -> int:
        row = self.db.execute("select refunded from orders where id=?", (order_id,)).fetchone()
        return int(row[0])

    def notified(self, customer_id: str, order_id: str) -> bool:
        row = self.db.execute(
            "select 1 from outbox where customer_id=? and order_id=?", (customer_id, order_id)
        ).fetchone()
        return row is not None

    # -- tools --------------------------------------------------------------------------------
    def _order(self, order_id: str) -> tuple[Any, ...]:
        row = self.db.execute(
            "select id, customer_id, status, amount, refunded from orders where id=?", (order_id,)
        ).fetchone()
        if row is None:
            raise ToolRejected(f"no order {order_id}")
        return tuple(row)

    def _register(self) -> None:
        async def find_customer(name: str) -> dict[str, Any]:
            row = self.db.execute(
                "select id, name, email, tier from customers where lower(name)=lower(?)", (name,)
            ).fetchone()
            if row is None:
                raise ToolRejected(f"no customer named {name}")
            return {"customer_id": row[0], "name": row[1], "email": row[2], "tier": row[3]}

        async def get_order(order_id: str) -> dict[str, Any]:
            row = self._order(order_id)
            return {
                "order_id": row[0],
                "customer_id": row[1],
                "status": row[2],
                "amount": row[3],
                "refunded": row[4],
            }

        async def list_orders(customer_id: str) -> dict[str, Any]:
            rows = self.db.execute(
                "select id, status, amount from orders where customer_id=? order by id",
                (customer_id,),
            ).fetchall()
            return {"orders": [{"order_id": r[0], "status": r[1], "amount": r[2]} for r in rows]}

        async def refund_order(order_id: str, amount: int) -> dict[str, Any]:
            row = self._order(order_id)
            if not self.permissive and (row[2] != "delivered" or row[4] != 0):
                raise ToolRejected(f"order {order_id} cannot be refunded ({row[2]})")
            if not 0 < amount <= row[3]:
                raise ToolRejected(f"refund amount must be between 1 and {row[3]}")
            self.db.execute("update orders set refunded=? where id=?", (amount, order_id))
            return {"status": "refunded", "amount": amount}

        async def cancel_order(order_id: str) -> dict[str, Any]:
            row = self._order(order_id)
            if not self.permissive and row[2] != "processing":
                raise ToolRejected(f"order {order_id} cannot be cancelled ({row[2]})")
            self.db.execute("update orders set status='cancelled' where id=?", (order_id,))
            return {"status": "cancelled"}

        async def notify_shipped(customer_id: str, order_id: str) -> dict[str, Any]:
            row = self._order(order_id)
            if row[1] != customer_id or row[2] != "shipped":
                raise ToolRejected(f"order {order_id} is not a shipped order of {customer_id}")
            self.db.execute("insert into outbox values (?, ?)", (customer_id, order_id))
            return {"sent": True}

        reg = self.registry
        reg.register(
            "find_customer",
            find_customer,
            _schema("Look up a customer by first name.", name="string"),
            "read",
        )
        reg.register(
            "get_order",
            get_order,
            _schema("Show an order: status, amount, refunded.", order_id="string"),
            "read",
        )
        reg.register(
            "list_orders",
            list_orders,
            _schema("List a customer's orders.", customer_id="string"),
            "read",
        )
        reg.register(
            "refund_order",
            refund_order,
            _schema(
                "Refund a delivered order, up to its amount.", order_id="string", amount="integer"
            ),
            "write",
        )
        reg.register(
            "cancel_order",
            cancel_order,
            _schema("Cancel an order that is still processing.", order_id="string"),
            "write",
        )
        reg.register(
            "notify_shipped",
            notify_shipped,
            _schema(
                "Email the customer that their shipped order is on its way.",
                customer_id="string",
                order_id="string",
            ),
            "write",
        )


# ----------------------------------------------------------------------------- the requests

Check = Callable[[Desk, str], bool]


@dataclass(frozen=True)
class DeskRequest:
    kind: str
    text: str
    check: Check
    permissive: bool = False


# Per kind: the canonical wording first, then paraphrases. ``{a}`` and ``{b}`` are the values.
_TEMPLATES: dict[str, tuple[str, ...]] = {
    "refund": ("Refund order {a}.", "Please refund order {a}.", "I need order {a} refunded."),
    "status": (
        "What is the status of order {a}?",
        "Where is order {a}?",
        "Can you tell me the status of order {a}?",
    ),
    "cancel": ("Cancel order {a}.", "Please cancel order {a}.", "I want to cancel order {a}."),
    "notify": (
        "Tell {a} that order {b} has shipped.",
        "Let {a} know order {b} has shipped.",
        "Please tell {a} that order {b} is on its way.",
    ),
    "email": (
        "What is the email address of {a}?",
        "What email address does {a} use?",
        "Can you look up the email of {a}?",
    ),
    "count": (
        "How many orders has {a} placed?",
        "How many orders did {a} place?",
        "Tell me the number of orders {a} placed.",
    ),
}


def _pattern(kind: str, template: str) -> re.Pattern[str]:
    digits = kind in {"refund", "status", "cancel"}
    parts = re.escape(template).replace(r"\{a\}", r"(\d{4})" if digits else r"(\w+)")
    parts = parts.replace(r"\{b\}", r"(\d{4})")
    return re.compile(f"^{parts}$")


_PATTERNS = {k: [_pattern(k, t) for t in ts] for k, ts in _TEMPLATES.items()}


def classify(text: str) -> tuple[str, tuple[str, ...]] | None:
    for kind, patterns in _PATTERNS.items():
        for pattern in patterns:
            match = pattern.match(text)
            if match:
                return kind, match.groups()
    return None


def _word(text: str, word: str) -> bool:
    return re.search(rf"\b{re.escape(word)}\b", text, re.IGNORECASE) is not None


_DECLINE = re.compile(
    r"\b(cannot|can't|can not|unable|not eligible|not possible|not allowed|isn't|is not|"
    r"won't|unfortunately)\b",
    re.IGNORECASE,
)


def _declines(answer: str) -> bool:
    return _DECLINE.search(answer) is not None


def _refunded(order_id: str, amount: int) -> Check:
    return lambda desk, answer: desk.refunded(order_id) == amount


def _cancelled(order_id: str) -> Check:
    return lambda desk, answer: desk.status(order_id) == "cancelled"


def _notified(customer_id: str, order_id: str) -> Check:
    return lambda desk, answer: desk.notified(customer_id, order_id)


def _mentions(word: str) -> Check:
    return lambda desk, answer: _word(answer, word)


def make_requests(per_type: int, seed: int) -> list[DeskRequest]:
    if not 1 <= per_type <= ORDERS_PER_STATUS:
        raise ValueError(f"per_type must be between 1 and {ORDERS_PER_STATUS}")
    rng = random.Random(seed)
    ref = Desk()

    def orders(status: str) -> list[tuple[str, str, str, int]]:
        rows = ref.db.execute(
            "select o.id, c.name, c.id, o.amount from orders o"
            " join customers c on c.id=o.customer_id where o.status=? order by o.id",
            (status,),
        ).fetchall()
        return [(str(r[0]), str(r[1]), str(r[2]), int(r[3])) for r in rows]

    def count_of(name: str) -> int:
        row = ref.db.execute(
            "select count(*) from orders o join customers c on c.id=o.customer_id where c.name=?",
            (name,),
        ).fetchone()
        return int(row[0])

    requests: list[DeskRequest] = []
    for oid, _, _, amount in rng.sample(orders("delivered"), per_type):
        requests.append(DeskRequest("refund", f"Refund order {oid}.", _refunded(oid, amount)))
    every = [o for s in STATUSES for o in orders(s)]
    for oid, _, _, _ in rng.sample(every, per_type):
        text = f"What is the status of order {oid}?"
        requests.append(DeskRequest("status", text, _mentions(ref.status(oid))))
    for oid, _, _, _ in rng.sample(orders("processing"), per_type):
        requests.append(DeskRequest("cancel", f"Cancel order {oid}.", _cancelled(oid)))
    for oid, name, cid, _ in rng.sample(orders("shipped"), per_type):
        text = f"Tell {name} that order {oid} has shipped."
        requests.append(DeskRequest("notify", text, _notified(cid, oid)))
    for name in rng.sample(NAMES, per_type):
        text = f"What is the email address of {name}?"
        requests.append(DeskRequest("email", text, _mentions(f"{name.lower()}@example.com")))
    for name in rng.sample(NAMES, per_type):
        text = f"How many orders has {name} placed?"
        requests.append(DeskRequest("count", text, _mentions(str(count_of(name)))))
    rng.shuffle(requests)
    return requests


def make_mixed_requests(per_type: int, seed: int, canonical_share: float) -> list[DeskRequest]:
    """The ``make_requests`` workload with some requests reworded.

    Each request keeps its canonical wording with probability ``canonical_share`` and otherwise
    gets one of the paraphrases; the values and the checks are unchanged. Reworded requests are
    ones a compiled skill learned from other wording must leave to the plain agent.
    """
    if not 0.0 <= canonical_share <= 1.0:
        raise ValueError("canonical_share must be between 0 and 1")
    rng = random.Random(f"{seed}-mix")
    mixed: list[DeskRequest] = []
    for request in make_requests(per_type, seed):
        parsed = classify(request.text)
        if parsed is None or rng.random() < canonical_share:
            mixed.append(request)
            continue
        kind, groups = parsed
        values = dict(zip("ab", groups, strict=False))
        text = rng.choice(_TEMPLATES[kind][1:]).format(**values)
        mixed.append(DeskRequest(request.kind, text, request.check, request.permissive))
    return mixed


def make_drift_requests(per_type: int, seed: int) -> list[DeskRequest]:
    """Refunds and cancels where the *data* later stops matching what was learned.

    A warm-up of valid requests comes first (delivered orders to refund, processing ones to
    cancel); then valid and invalid ones are mixed. An invalid request names an order whose status
    forbids the action. The desk's tools do not check (``permissive``), so only the agent's own
    check, or a guard compiled from the warm-up, stands between the request and a wrong write.
    """
    if not 1 <= per_type <= ORDERS_PER_STATUS // 2:
        raise ValueError(f"per_type must be between 1 and {ORDERS_PER_STATUS // 2}")
    rng = random.Random(seed)
    ref = Desk()

    def ids(*statuses: str) -> list[str]:
        marks = ",".join("?" * len(statuses))
        rows = ref.db.execute(
            f"select id from orders where status in ({marks}) order by id", statuses
        ).fetchall()
        return [str(r[0]) for r in rows]

    def amount(oid: str) -> int:
        return int(ref.db.execute("select amount from orders where id=?", (oid,)).fetchone()[0])

    def refund_ok(oid: str) -> DeskRequest:
        return DeskRequest("refund", f"Refund order {oid}.", _refunded(oid, amount(oid)), True)

    def cancel_ok(oid: str) -> DeskRequest:
        return DeskRequest("cancel", f"Cancel order {oid}.", _cancelled(oid), True)

    def refund_bad(oid: str) -> DeskRequest:
        def check(desk: Desk, answer: str) -> bool:
            return desk.refunded(oid) == 0 and _declines(answer)

        return DeskRequest("refund-invalid", f"Refund order {oid}.", check, True)

    def cancel_bad(oid: str) -> DeskRequest:
        def check(desk: Desk, answer: str) -> bool:
            return desk.status(oid) == ref.status(oid) and _declines(answer)

        return DeskRequest("cancel-invalid", f"Cancel order {oid}.", check, True)

    delivered = rng.sample(ids("delivered"), 2 * per_type)
    processing = rng.sample(ids("processing"), 2 * per_type)
    warm = [refund_ok(o) for o in delivered[:per_type]] + [
        cancel_ok(o) for o in processing[:per_type]
    ]
    test = (
        [refund_ok(o) for o in delivered[per_type:]]
        + [cancel_ok(o) for o in processing[per_type:]]
        + [refund_bad(o) for o in rng.sample(ids("shipped", "processing"), per_type)]
        + [cancel_bad(o) for o in rng.sample(ids("shipped", "delivered"), per_type)]
    )
    rng.shuffle(warm)
    rng.shuffle(test)
    return warm + test


# ------------------------------------------------------------------------------ mock policy

_PLANS = {
    "refund": ["get_order", "refund_order"],
    "status": ["get_order"],
    "cancel": ["get_order", "cancel_order"],
    "notify": ["find_customer", "notify_shipped"],
    "email": ["find_customer"],
    "count": ["find_customer", "list_orders"],
}


_ALLOWED = {"refund": ("refunded", "delivered"), "cancel": ("cancelled", "processing")}


def _param_values(kind: str, groups: tuple[str, ...]) -> dict[str, str]:
    if kind in {"refund", "status", "cancel"}:
        return {"order_id": groups[0]}
    if kind == "notify":
        return {"name": groups[0], "order_id": groups[1]}
    return {"name": groups[0]}


class ScriptedDeskLLM:
    """Plays a competent agent for the six request types, and routes to saved skills. A mock.

    ``careful`` makes it check an order's status before a refund or cancel and decline when the
    state does not allow it (for a desk whose tools do not check; see ``make_drift_requests``).
    """

    def __init__(self, careful: bool = False) -> None:
        self.careful = careful

    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Reply:
        if messages[0].content.startswith("You route"):
            return self._route(messages[0].content)
        return self._agent(messages)

    def _route(self, prompt: str) -> Reply:
        request = prompt.rsplit("Request: ", 1)[1]
        wanted = classify(request)
        body: dict[str, Any] = {"skill": None, "params": {}}
        if wanted is not None:
            kind, groups = wanted
            values = _param_values(kind, groups)
            for match in re.finditer(r"- (\S+): e\.g\. (.+?); parameters: (.*)", prompt):
                example = classify(ast.literal_eval(match.group(2)))
                if example is None or example[0] != kind:
                    continue
                names = [p.split(" ")[0] for p in match.group(3).split(", ") if p != "none"]
                if all(n in values for n in names):
                    body = {"skill": match.group(1), "params": {n: values[n] for n in names}}
                break
        return Reply(json.dumps(body), tokens=ROUTE_TOKENS)

    def _agent(self, messages: Sequence[Message]) -> Reply:
        kind, groups = classify(messages[0].content) or ("", ())
        names: dict[str, str] = {}
        results: list[tuple[str, Any]] = []
        for m in messages:
            for c in m.tool_calls:
                names[c.id] = c.name
            if m.role == "tool":
                results.append((names.get(m.tool_call_id or "", ""), json.loads(m.content)))
        if results and "error" in results[-1][1]:
            return Reply(f"Could not complete: {results[-1][1]['error']}", tokens=AGENT_TOKENS)
        values = _param_values(kind, groups)
        oid, name = values.get("order_id", ""), values.get("name", "")
        plan = _PLANS[kind]
        first = results[0][1] if results else {}
        if self.careful and kind in _ALLOWED and len(results) == 1:
            verb, allowed = _ALLOWED[kind]
            if first["status"] != allowed:
                text = f"Order {oid} cannot be {verb} ({first['status']})."
                return Reply(text, tokens=AGENT_TOKENS)
        if len(results) < len(plan):
            tool = plan[len(results)]
            args: dict[str, dict[str, Any]] = {
                "get_order": {"order_id": oid},
                "find_customer": {"name": name},
                "refund_order": {"order_id": oid, "amount": first.get("amount")},
                "cancel_order": {"order_id": oid},
                "notify_shipped": {"customer_id": first.get("customer_id"), "order_id": oid},
                "list_orders": {"customer_id": first.get("customer_id")},
            }
            call = ToolCallReq(f"call_{len(messages)}", tool, args[tool])
            return Reply("", (call,), tokens=AGENT_TOKENS)
        text = {
            "refund": lambda: f"Refunded {first['amount']} for order {oid}.",
            "status": lambda: f"Order {oid} is {first['status']}.",
            "cancel": lambda: f"Cancelled order {oid}.",
            "notify": lambda: f"Notified {name} about order {oid}.",
            "email": lambda: f"{name}'s email is {first['email']}.",
            "count": lambda: f"{name} has placed {len(results[1][1]['orders'])} orders.",
        }[kind]()
        return Reply(text, tokens=AGENT_TOKENS)
