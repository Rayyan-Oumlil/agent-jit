# Support-desk workload (plan C, option 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (inline). Steps use checkbox syntax.

**Goal:** A repetitive tool-using workload with real structure (lookups, a few writes, a few computed answers) on a
sample SQLite database, run by a local Ollama model, to measure agent-jit's net tokens, hit rate and fallbacks against the
baselines. No API spend.

**Architecture:** `adapters/ollama.py` is an `LLMClient` over `/api/chat` with real token counts. `eval/supportdesk.py`
holds the database, the structured tools (the SQL lives inside them), the request generator, the per-episode success
checks and a scripted mock policy. `benchmarks/support_desk_eval.py` runs the systems and writes JSON.

**Spec:** `docs/PLAN.md` section 6 (payback curve on a repetitive workload), `docs/appworld-results.md` (why AppWorld did not compile).

## Global Constraints
- Local models only; temperature 0. Tokens are Ollama's `prompt_eval_count + eval_count`, never estimated.
- Request types are fixed before any model run. Six types x six requests, shuffled with a fixed seed.
- Two request types are deliberately not compilable (a count the model computes; a free listing) so refusals show.
- Success is a state check on the episode's own database or the answer text, never "the agent said done".
- Every number in docs comes from a committed script; a scripted-mock result is labeled as an upper bound, not a model.

## Review Focus
- A tool failure (`ToolRejected`) must reach the model as an error result, never as success.
- Each episode gets a fresh database, so a write in one episode cannot make another pass or fail.
- The mock policy must not be able to pass a check the real data would fail.

### Task 1: Ollama client
Files: `src/agent_jit/adapters/ollama.py`, `tests/unit/test_ollama_adapter.py`.
Produces: `class OllamaLLM(model: str, num_ctx: int = 8192, post: Callable[[dict], dict] | None = None)` with
`async complete(messages, tools) -> Reply`, `tokens_used`, `calls`.
- [ ] Tests: messages/tools convert to Ollama's format (assistant tool_calls, tool role with `tool_name`); reply tool calls
  get ids `call_<n>`; tokens = prompt_eval_count + eval_count; two calls accumulate `tokens_used`; `think: false`, temperature 0.
- [ ] Implement with an injectable `post`; default posts to `http://localhost:11434/api/chat` in a thread. Commit.

### Task 2: Desk environment
Files: `src/agent_jit/eval/supportdesk.py`, `tests/unit/test_supportdesk.py`.
Produces: `class Desk(seed: int = 7)` with `.tools: ToolRegistry`, `.db`; `make_requests(count_per_type: int, seed: int) -> list[DeskRequest]`
where `DeskRequest(kind: str, text: str, check: Callable[[Desk, str], bool])`; `class ScriptedDeskLLM` (mock policy and router).
Tools: `find_customer(name)`, `get_order(order_id)`, `list_orders(customer_id)` (reads); `refund_order(order_id, amount)`,
`cancel_order(order_id)`, `notify_shipped(customer_id, order_id)` (writes).
Request types: refund order N; status of order N; cancel order N; tell NAME order N has shipped; email address of NAME;
how many orders has NAME placed (computed, not compilable).
- [ ] Tests: refund of a non-delivered order raises `ToolRejected` and changes nothing; cancel only when processing; checks pass
  when the scripted policy runs each type on a fresh desk and fail when nothing is done; fresh desk per call; requests deterministic per seed.
- [ ] Implement; commit.

### Task 3: Runner and run
Files: `benchmarks/support_desk_eval.py`.
- [ ] Systems: plain, exact, semantic, loop, jit; `--llm mock|ollama`, `--model`, `--per-type`, `--out`; each episode a fresh `Desk`.
- [ ] Run mock (upper bound), then the local model in the background. Commit scripts and results.
- [ ] Write `docs/support-desk-results.md` from the JSON only; README row; push.
