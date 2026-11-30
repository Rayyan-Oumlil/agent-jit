# Traffic mix: what happens when requests do not repeat their wording

`benchmarks/traffic_mix_eval.py` (source `benchmarks/results/traffic_mix_mock.json`; reproduce with
`python benchmarks/traffic_mix_eval.py`). The 36-request support-desk workload with some requests
reworded (three wordings per request kind, values unchanged). A skill runs only for the wording it
was learned from (the request-shape gate), so a reworded request goes to the plain agent, but the
router's call is still paid on every request. Mock policy, three seeds, token change of agent-jit
against the plain agent on the same requests, compile cost included (0).

| Canonical wording share | Token change per seed (11 / 12 / 13) | Mean | Hit rate (mean) | Success (all systems) |
|---|---|---|---|---|
| 100% | -16.7% / -9.7% / -28.5% | -18.3% | 36% | 36/36 |
| 75% | -1.0% / -0.3% / -17.0% | -6.1% | 25% | 36/36 |
| 50% | -7.3% / +0.7% / +10.1% | +1.2% | 19% | 36/36 |
| 25% | +2.1% / +5.9% / -9.7% | -0.6% | 19% | 36/36 |
| 0% | -7.3% / -9.7% / -17.0% | -11.3% | 29% | 36/36 |

What this shows and does not show:

- **Success never changed:** 36/36 for both systems in every cell. Reworded requests cost
  tokens, not correctness.
- **The saving is not guaranteed and can turn into a cost.** One seed at 50% canonical wording used
  10% *more* tokens than the plain agent: requests that never compile still pay the router call.
- **The means are not monotone in the share** (the 0% row beats the 25% row) because with 36
  requests the result depends on how many same-wording repeats of one kind a seed happens to
  contain. Read the spread (about -29% to +10%), not the trend. Even at 0% the paraphrases repeat
  among themselves, so this is not a "nothing repeats" test; AppWorld, where nothing compiled, is.
- Scripted policy and a scripted router with a constant 40-token cost: a real router's cost would
  shift every number here. The ROI gate (`roi.py`) exists to decline skills whose saving is below the
  router cost, but it does not remove the router call paid on requests that match nothing.
