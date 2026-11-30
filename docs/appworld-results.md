# AppWorld results (2026-11-29)

Everything here is from committed scripts; the raw files are in `benchmarks/results/`. Costs are estimates from
list prices (`PRICE_PER_MTOK` in `src/agent_jit/adapters/anthropic.py`), not billed amounts. Model: `claude-haiku-5-5`.
Success is AppWorld's own evaluator, and agent-jit used that same evaluator as its success signal (an oracle).

## Triple run: plain agent vs agent-jit, 5 scenarios x 3 tasks
Command (AppWorld venv, key from `ANTHROPIC_API_KEY`):
`python benchmarks/appworld_eval.py --llm haiku --scenarios 5 --systems plain jit --budget-usd 1.0`
Selection rule, fixed before the run: every 6th train scenario, first 5, each scenario's three tasks in order.
Raw: `appworld_triples.json`. Diagnosis: `python benchmarks/explain_compile.py ...` -> `appworld_triples_diagnosis.json`.

| | Plain agent | agent-jit |
|---|---|---|
| Tasks passed | 12 / 15 | 12 / 15 |
| Compiled (hit rate) | 0 | **0** |
| API calls | 119 | 113 |
| Total tokens (all kinds) | 1,980,244 | 1,854,299 |
| Estimated cost | $0.087 | $0.076 |
| Failures | 3 x "agent did not finish" (12-turn cap) | 2 x finished with an empty answer, 1 x "agent did not finish" |

**Reading it.** agent-jit never compiled anything, so the 6% fewer tokens is not a saving from compiled skills: with
zero hits both systems ran the same plain agent, and the difference is run-to-run variation of the model (Haiku was
sampled at the API's default temperature) and which tasks hit the turn cap. There is no savings result here.

**Why nothing compiled** (offline replay of the 14 recorded traces, no model calls):
1. **The three tasks of a scenario are not the same task with new values.** They differ in logic (for example "most
   liked song in my playlists", "least played song in my songs", "most played song in my albums"), and their traces
   have 67, 25 and 21 steps. Among the 12 successful traces there are 11 distinct tool sequences, so a compile
   needs at least two traces of one sequence and almost no sequence repeats.
2. **The one pair that did repeat was refused** (the two "artist most recommended" runs, 6 steps each):
   `spotify__login.password: value is not traceable...`. The password sits in a list returned by
   `supervisor__show_account_passwords`, at the position of the app's account. `provenance.py` only binds values
   from list index 0, a documented limit (the guards cover index 0 only), so a lookup of "the item for account X"
   cannot be bound. This is a real gap in the compiler for a common pattern (select an item from a list), not
   specific to this benchmark.

**Caveats.** 15 episodes per system, one attempt each. The two systems' trajectories differ run to run. Test-Normal
(the plan's credibility set) has not been run; its tasks are not available locally.

## Follow-up: list items past the first (same traces, no model calls)
Commit "later list items": a read argument may now bind to a list item past the first, with guards on that item's
fields (writes still may not). Replaying the compiler on the same saved traces
(`benchmarks/results/appworld_triples_diagnosis_after_list_items.json`): the login password now binds, and the
one repeating pair is **still refused**, now at `supervisor__complete_task.answer`: the answer (the most
recommended artist) was computed by the model by comparing counts, so it is not a copy of any tool output.
Result: still 0 compiled skills on this workload. Question-style AppWorld tasks end in a value the model derives,
which this compiler cannot reproduce; workflow-style tasks (a fixed chain of lookups and writes whose arguments
flow from earlier outputs) are the ones it can.

## Earlier measurements
- Three local models, 10 train tasks each: 0 / 30 passed. See `docs/week1-appworld-checks.md`.
- Haiku, plain agent, first 5 tasks of the stride-9 sample: 2 of the 3 finished tasks passed, stopped by the cap at about $0.03.

## Spend so far on the Anthropic key (estimated)
Smoke test about $0.029 + triple run about $0.163 = about **$0.19** in total.
