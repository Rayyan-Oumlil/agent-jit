
## 2026-11-29: CI was red for the whole of milestone 3 and I never looked
- What happened: `pytest` failed on Python 3.12 (a test that assumed 3.11's JSON recursion limit) on
  every push for a day; I only ran the suite locally on 3.11 and never checked GitHub Actions.
- Rule: after every push, run `gh run list --limit 1` and read the result before saying "pushed" or
  "done". CI has a Python version matrix; a local green run on one version does not count.
- Rule: a test must not depend on an interpreter's internal limit (recursion depth, parser depth);
  make the code enforce its own limit and test that.
