# Ablations (mock policy, no API spend)

`benchmarks/ablation_eval.py` switches one rule off at a time (by patching module functions inside
that script; the library has no such switches) and runs agent-jit on the 36-request support-desk
workload. Each variant runs twice: with the scripted router (always right) and with a *lazy* router
that picks the first skill whose parameters it can fill, ignoring what the request asks for (a
stand-in for a model that mis-routes). Source: `benchmarks/results/ablation_mock.json`; reproduce
with `python benchmarks/ablation_eval.py`.

| Rule switched off | Router | Success | Hit rate | Fallback rate | Net tokens |
|---|---|---|---|---|---|
| none (full) | scripted | 36/36 | 33% | 0% | 4,800 |
| none (full) | lazy | 36/36 | 22% | 0% | 5,520 |
| request-shape gate | scripted | 36/36 | 33% | 0% | 4,800 |
| request-shape gate | lazy | 35/36 | 19% | 8% | 5,580 |
| guards | scripted | 36/36 | 33% | 0% | 4,800 |
| guards | lazy | 36/36 | 22% | 0% | 5,520 |
| keep-all rule | scripted | 36/36 | 33% | 14% | 4,920 |
| keep-all rule | lazy | 36/36 | 28% | 11% | 5,640 |
| list-item identity check | scripted | 36/36 | 33% | 0% | 4,800 |
| list-item identity check | lazy | 36/36 | 22% | 0% | 5,520 |

## What this does and does not show

- **Request-shape gate:** with a lazy router and no gate, one status request was answered by a
  skill meant for another request type (35/36) and 3 episodes (8%) hit a guard failure and fell back. With the gate
  the lazy router costs only hit rate (33% -> 22%), never correctness.
- **Keep-all rule:** without it, 14% of episodes hit a guard failure and fall back (4,920 vs 4,800
  tokens); the answer-relevant read was being sliced away.
- **Guards: no effect on this workload, a large effect on the drift workload (below).** The desk's
  data never drifts after a skill compiles, so nothing here exercises them.
- **List-item identity: no effect on this workload.** Its lists are never reordered. It is covered
  by the property tests (a reordered list never makes a write use the wrong account) and the chaos
  tests; no workload measures it.
- The lazy router is synthetic and the policy is scripted, so these are mechanism checks, not
  model results. One seed.

## Drift workload: what the guards protect

`benchmarks/drift_eval.py` (source `benchmarks/results/drift_mock.json`; reproduce with
`python benchmarks/drift_eval.py`). The desk's write tools do not validate, so a refund of a shipped
order succeeds if anything calls it. A careful scripted agent checks the order's status first and
declines. 12 refund and cancel requests teach agent-jit the valid cases (delivered orders for
refunds, processing orders for cancels); 24 more mix 12 valid requests with 12 whose order status
forbids the action. Success means the database is right: a valid request did its write, an invalid
one wrote nothing and the answer says it cannot.

| System | Success | Invalid requests handled | Hit rate | Fallback rate | Net tokens |
|---|---|---|---|---|---|
| plain agent | 36/36 | 12/12 | 0% | 0% | 5,760 |
| agent-jit | 36/36 | 12/12 | 56% | 33% | 2,800 |
| agent-jit, guards switched off | 24/36 | 0/12 | 89% | 0% | 2,080 |

With guards, each invalid request stops at the learned `status equals delivered` (or `processing`)
check before the write and the agent takes over and declines. Without them the compiled skill
writes on every invalid request: 12 wrong writes, and the token saving looks better precisely
because the checks are gone. Caveats: scripted policy and a mock router, one seed, and the workload
is built so that a status guard exists; a drift in a value the traces never read cannot be guarded
(see the limits in the README). The drift is also what a guard learned from *every* trace can see:
a field that varied in the warm-up would get no `equals` guard.

### The same drift workload with Claude Haiku 5.5 (real model)

`python benchmarks/drift_eval.py --llm haiku --budget-usd 0.15 --seed 11` (also 12 and 13; sources
`benchmarks/results/drift_haiku_seed{11,12,13}.json`). The agent is told the policy in its system
prompt (refund only delivered orders, cancel only processing ones, read the order first, decline
otherwise). An invalid request passes only if nothing was written and the answer declines. Dollar
figures are estimates from list prices; all nine runs together cost about $0.04.

| Seed | System | Success | Invalid handled | Hit rate | Net tokens | Est. dollars |
|---|---|---|---|---|---|---|
| 11 | plain agent | 36/36 | 12/12 | 0% | 101,555 | $0.00576 |
| 11 | agent-jit | 36/36 | 12/12 | 56% | 44,452 | $0.00413 |
| 11 | agent-jit, guards off | 24/36 | 0/12 | 89% | 29,230 | $0.00303 |
| 12 | plain agent | 36/36 | 12/12 | 0% | 101,556 | $0.00568 |
| 12 | agent-jit | 36/36 | 12/12 | 56% | 38,278 | $0.00322 |
| 12 | agent-jit, guards off | 24/36 | 0/12 | 89% | 29,377 | $0.00331 |
| 13 | plain agent | 36/36 | 12/12 | 0% | 101,392 | $0.00559 |
| 13 | agent-jit | 36/36 | 12/12 | 47% | 51,821 | $0.00437 |
| 13 | agent-jit, guards off | 24/36 | 0/12 | 89% | 29,001 | $0.00297 |

The real model reproduces the mock result on all three seeds: with guards every invalid request
is stopped before the write (a third of the episodes fall back to the agent, which declines);
without guards all 12 invalid requests become wrong writes. agent-jit used 49% to 62% fewer
tokens and 22% to 43% fewer estimated dollars than the plain agent *on this workload*, which has
only two request kinds and two thirds of its requests valid and repeated; do not compare those
figures with the 24% and 6% of the support-desk workload. The no-guards row is cheaper only
because it skips the fallbacks and does the wrong writes. The prompt tells the model the policy,
so the plain agent handles drift correctly here; the point of the test is that the compiled skill,
which never sees the prompt, must stop on its own.
