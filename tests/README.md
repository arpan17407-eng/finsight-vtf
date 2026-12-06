# Tests

The automated test suite lives in `tests/test_pipeline.py` and covers the whole pipeline.

## How to run

From the repository root:

```bash
uv sync
uv run pytest -v
```

Expected result: `24 passed` (about 15 to 20 seconds on a laptop). No API key or network access is needed.

Useful variations:

```bash
uv run pytest -q                                          # short output
uv run pytest tests/test_pipeline.py::TestGenerator -v    # one test class
uv run pytest -k "mutation" -v                            # tests matching a name
```

Note: the reporter test regenerates report files, so `git status` may show `outputs/` as modified afterwards. This does not change the committed sample run; `git restore outputs/` undoes it.

## What the tests cover

| Test class | What it checks |
|---|---|
| `TestGenerator` | Each of the 6 families produces a valid dashboard spec; the same seed always gives the same spec (seeds 100, 101, 102); tier 3 includes degradation settings |
| `TestRendererAndGates` | Every family renders and passes the layout and validation gates; occlusion overlap on the abstention variants; tier 3 degraded rendering; the visual counterfactual changes both the image and the correct answer |
| `TestVerifierAndMutations` | Numeric tolerances; abstention logic; structured JSON checks every required field; the mutation suite rejects 100% of deliberately broken answers |
| `TestEvaluatorAndReporter` | Baselines and simulated profiles run offline and the reports are produced |

## Full pipeline run (not part of pytest)

```bash
uv run vtf run-all --seeds 100-105 --families all --tiers all --out outputs_run
```

This runs generation, validation with counterfactuals, mutation testing, offline evaluation and reporting end to end.