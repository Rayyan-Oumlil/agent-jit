# Evaluation: what was measured and how to reproduce it

The harness lives under `src/agent_jit/adapters/`, `src/agent_jit/eval/` and `benchmarks/`:

- `adapters/appworld.py`: exposes AppWorld's APIs as discrete tools (reads: `show_*`, `search_*`,
  `login`; everything else is treated as a write).
- `adapters/anthropic.py`: a client restricted to `claude-haiku-5-5`. It refuses a call whose
  estimated size (about 3 characters per token, plus the largest possible reply) would take the spend
  past the budget, and tracks usage per token kind because cache reads and writes are priced
  differently. The estimate is rough, so the budget is a tight guard, not an exact limit.
- `eval/`: baselines (plain agent, exact-match cache, a lexical semantic cache, a one-shot replay in
  the spirit of LOOP), metrics (net tokens including compile tokens, hit/fallback rate, latency
  percentiles) and an episode harness that scores every episode with the environment's own check.
- `benchmarks/appworld_eval.py --llm mock` runs all of it on real AppWorld worlds with a mock model
  (plumbing only, it never solves a task).

Caveats that apply to any result from this harness: the success signal agent-jit records with is
AppWorld's own ground-truth evaluator (an oracle, which a deployment would not have), the baselines
record runs whether or not they succeeded, the JIT's latency includes that one evaluator call per
run, and the cost of a run is estimated from list prices, not billed.

Measured results, with the command that reproduces each:

| What | Result | Command |
|---|---|---|
| AppWorld facts: 457 function-calling tools, 256,659 characters of schema, train 90 / dev 57 tasks, scorer accepts the known answer | see the JSON | `python benchmarks/appworld_facts.py` |
| Three local models (gemma4:e4b, qwen3.5:9b, nemotron-3-nano:4b) on 10 AppWorld train tasks each | 0/30 passed | `python benchmarks/appworld_check1.py --models gemma4:e4b qwen3.5:9b nemotron-3-nano:4b` (inside the AppWorld venv) |
| Haiku 5.5 on 5 AppWorld scenarios x 3 tasks, plain agent vs agent-jit | 12/15 passed by both; agent-jit compiled 0 skills (no savings result), see the diagnosis | `python benchmarks/appworld_eval.py --llm haiku --scenarios 5 --systems plain jit --budget-usd 1.0`; details in [appworld-results.md](appworld-results.md) |
| Support-desk workload (36 requests, 6 types), gemma4:e4b, plain vs agent-jit | plain 31/36, 38,976 tokens; jit 33/36, 39% hit, 30,458 tokens (-22%); loose caches 8/36 | `python benchmarks/support_desk_eval.py --llm ollama --model gemma4:e4b`; details in [support-desk-results.md](support-desk-results.md) |
| Same workload on Haiku 5.5, 3 seeds, plain vs agent-jit | 108/108 for both; tokens 99,326 vs 75,016 on average (-24%, range -19% to -33%), but estimated dollars only about -6% (range -4.5% to -8%) because most tokens are cheap cache reads; about $0.04 per pass | `python benchmarks/support_desk_eval.py --llm haiku --budget-usd 0.15 --systems plain jit --seed 11` (also 12, 13) |
| Drift workload: tools that do not validate, valid and invalid orders mixed after a warm-up; mock policy and Haiku 5.5 (3 seeds) | both: plain 36/36; agent-jit 36/36 (12/12 invalid requests stopped by a guard); agent-jit with guards switched off 24/36, 12 wrong writes. Haiku: 49% to 62% fewer tokens than plain on this workload | `python benchmarks/drift_eval.py` and `--llm haiku --budget-usd 0.15 --seed 11` (also 12, 13); details in [ablations.md](ablations.md) |
| Reworded traffic: 0 to 100% of requests paraphrased, mock policy, 3 seeds | success unchanged (36/36); token change versus the plain agent from about -29% to +10%, so a saving is not guaranteed when wording does not repeat | `python benchmarks/traffic_mix_eval.py`; details in [traffic-mix.md](traffic-mix.md) |

Payback chart (Haiku, three seeds; cumulative net tokens, compile cost included, which is 0 here):
![cumulative net tokens, plain vs agent-jit](payback-haiku.svg)
Regenerate with `python benchmarks/plot_payback.py`. The curves flatten once skills compile; the
dollar saving is smaller than this token view suggests (see the results doc).

Also: ablations of the safety rules in [ablations.md](ablations.md), a write-up (also at https://rayyan-oumlil.github.io/agent-jit/blog-post) in
[blog-post.md](blog-post.md), and details and caveats in
[week1-appworld-checks.md](week1-appworld-checks.md).
