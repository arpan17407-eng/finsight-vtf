# FinSight-VTF: Visual Task Factory for Dense Financial Dashboards

Innodata AI Hackathon, Track 2 (Visual Problem & Model Evaluation). Team: Highest in the Room (Arpan).

FinSight-VTF generates synthetic financial dashboards (dual axes, truncated axes, dense legends, waterfalls, occluded values) from a seeded data spec, writes questions whose answers are computed from that spec (no language model in the ground-truth loop), validates every task, and scores AI models on them.

- Live inspector: https://arpan17407-eng.github.io/finsight-vtf/
- Technical report: [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)
- Submission deck: [docs/FinSight_VTF_submission_deck.pptx](docs/FinSight_VTF_submission_deck.pptx)

## What is in the benchmark

108 tasks = 6 seeds (100 to 105) x 6 task families x 3 difficulty tiers.

Families: dual-axis cross-read, axis distortion audit, cross-panel reconciliation, dense legend series tracing, visual anomaly and waterfall, abstention and occlusion.
Tiers: `tier_1_clean`, `tier_2_dense`, `tier_3_degraded` (scan-style artifacts).

## Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/) for the environment and dependencies

Packages (versions in `pyproject.toml`): matplotlib (rendering), Pillow (degradation), NumPy (noise and pixel checks), pydantic (typed specs), pytest (tests). Live model adapters use only the standard library.

## How to run

```bash
uv sync

# Full pipeline: generate, validate, mutation test, offline evaluation, report
uv run vtf run-all --seeds 100-105 --families all --tiers all --out outputs_run

# Tests (expected: 24 passed)
uv run pytest -v

# Open the interactive inspector
# Windows: start outputs_run\reports\inspector.html
```

The committed `outputs/` folder holds the sample run used in the report. Use a different `--out` folder (for example `outputs_run`) to avoid overwriting it. No API key is needed for any of the above.

### Individual stages

```bash
uv run vtf generate --seeds 100-105 --families all --tiers all --out outputs_run
uv run vtf validate --tasks-dir outputs_run/tasks --counterfactuals
uv run vtf mutate-test --tasks-dir outputs_run/tasks
uv run vtf evaluate --tasks-dir outputs_run/tasks --mode all-offline --out outputs_run/eval_results
uv run vtf report --tasks-dir outputs_run/tasks --eval-dir outputs_run/eval_results --out outputs_run/reports
```

### Optional: live model evaluation

Copy `.env.example` to `.env`, add one API key (for example `GEMINI_API_KEY`), then:

```bash
uv run vtf evaluate --tasks-dir outputs_run/tasks --mode live --models gemini/gemini-3.5-flash-lite --out outputs_run/eval_live
```

Model names change over time; check the provider's current model list. A six-task live pilot (Gemini 3.5 Flash-Lite, 4 of 6 correct) is in `outputs_live_subset/eval`.

## Repository layout

```
src/finsight_vtf/
  cli.py          vtf command line (run-all, generate, validate, mutate-test, evaluate, report)
  schema.py       typed data models
  generator.py    seeded world-state (dashboard spec) generator
  renderer.py     image renderer and layout tracker
  synthesizer.py  questions, oracle answers and verifier specs
  verifier.py     typed answer verifier
  gates.py        validation gates, counterfactual check and mutation suite
  evaluator.py    baselines, simulated profiles and live evaluation
  providers.py    live model adapters (OpenRouter, Gemini, OpenAI, Anthropic)
  reporter.py     charts, SUMMARY.md and HTML inspector
tests/            automated tests (see tests/README.md)
outputs/          sample run: tasks, reports, validation and mutation reports
outputs_live_subset/eval/   six-task live pilot results
docs/             technical report and submission deck
```

## Results at a glance (sample run in `outputs/`)

- 108 of 108 tasks pass the validation gates
- 357 of 357 broken answers rejected by the verifier (100% mutant kill rate)
- 24 of 24 tests pass
- Regenerating with the same seeds gives an identical manifest (only the timestamp differs)

The `simulated/` model profiles validate the harness; they are not measurements of real models.