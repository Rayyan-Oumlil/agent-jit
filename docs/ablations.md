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
- **Guards and list-item identity: no effect on this workload.** The desk's data never drifts after
  a skill compiles and its lists are never reordered, so nothing here exercises them. That is a
  limit of the workload, not evidence the rules are unnecessary: they are covered by the
  property tests (a mutating tool never runs after a failed guard; a reordered list never makes a
  write use the wrong account) and by the chaos tests. A drift workload for these two is not built.
- The lazy router is synthetic and the policy is scripted, so these are mechanism checks, not
  model results. One seed.
