# FinSight-VTF — Visual Task Factory for Dense Quantitative & Financial Dashboards

> **Innodata AI Hackathon — Track 2: Visual Problem & Model Evaluation**

## Overview

**FinSight-VTF** is an automated visual task factory and multimodal evaluation pipeline targeting **dense quantitative and financial intelligence dashboards**. Rather than collecting static benchmarks vulnerable to contamination or OCR shortcuts, FinSight-VTF synthesizes structured financial world states (`DashboardSpec`), renders exact `1600×1000` multi-panel dashboards with pixel-level bounding-box tracking (`LayoutRegistry`), derives algebraic oracle reference answers without any LLM in the ground-truth loop, and validates every generated task through independent visual, counterfactual, and mutation gates.

## 6 Visual Capabilities Tested

| Family | Visual Capability | Why OCR / Text Priors Fail | Answer Type |
|---|---|---|---|
| `dual_axis_cross_read` | Left vs. right Y-axis attribution & cross-scale arithmetic | No inline point value labels; must align bars/lines to distinct axes | `NUMERIC` |
| `axis_distortion_audit` | Detecting truncated baselines, inverted Y-axes, and `log10` scales | Bar heights visually contradict true axis tick magnitudes | `STRUCTURED_JSON` |
| `cross_panel_reconciliation` | Reconciling plotted stacked bar heights against ledger tables | Table looks internally plausible even when chart stack contradicts it | `STRUCTURED_JSON` |
| `dense_legend_series_tracing` | Matching color + marker + dash style across crossing lines | Curves intersect repeatedly with no point text labels | `ORDERED_LIST` / `NUMERIC` |
| `visual_anomaly_and_waterfall` | Decoding `////` Pro-Forma hatching & thick red audit-flag borders | Companion table omits visual flag encodings | `STRUCTURED_JSON` |
| `abstention_and_occlusion` | Calibrated `ABSTAIN` under redaction, legend overlap, clipped axis, or omitted legend entries vs. readable controls | Requires geometric verification of visual insufficiency | `ABSTENTION` / `NUMERIC` |

## 3 Controlled Difficulty Tiers

- **`tier_1_clean`**: Crisp institutional light/editorial themes, moderate density.
- **`tier_2_dense`**: High density (more periods/series, dark terminal themes, tighter gridlines).
- **`tier_3_degraded`**: Realistic document capture degradations (rotation skew, Gaussian blur, illumination vignette, contrast compression, scan noise, and JPEG artifacts).

## Quick Start

```bash
# 1. Install dependencies (Python >= 3.11 via uv)
uv sync

# 2. Run automated unit, integration, counterfactual, and mutation tests
uv run pytest -v

# 3. Run the entire end-to-end pipeline (generate -> validate -> mutate-test -> evaluate -> report)
uv run vtf run-all --seeds 100-105 --families all --tiers all --out outputs
```

### Individual CLI Commands

```bash
# Generate task packages
uv run vtf generate --seeds 100-105 --families all --tiers all --out outputs

# Run independent validation gates + visual counterfactual checks
uv run vtf validate --tasks-dir outputs/tasks --counterfactuals

# Run verifier mutation testing (deliberately broken answer detection)
uv run vtf mutate-test --tasks-dir outputs/tasks

# Run offline baselines & dry-run VLM profiles
uv run vtf evaluate --tasks-dir outputs/tasks --mode all-offline --out outputs/eval_results

# Run live frontier VLMs (requires API key in .env or environment)
uv run vtf evaluate --tasks-dir outputs/tasks --mode live \
  --models openrouter/google/gemini-2.5-pro,openrouter/openai/gpt-4.1 \
  --out outputs/eval_results_live

# Generate PNG charts, Markdown summary, and interactive HTML Task Inspector
uv run vtf report --tasks-dir outputs/tasks --eval-dir outputs/eval_results --out outputs/reports
```

## Verified Benchmark Summary (108 Tasks)

From `uv run vtf run-all --seeds 100-105 --families all --tiers all --out outputs`:

- **Automated Test Suite (`pytest`):** `24/24` tests passing
- **Independent Validation Gates & Counterfactuals:** `108/108` tasks passed (`outputs/validation_report.json`)
- **Verifier Mutation Kill Rate:** `357/357` broken answers rejected (`100.0%` kill rate, `outputs/mutation_report.json`)
- **Offline Baselines & Simulated Dry-Run Profiles** (`outputs/eval_results/summary.json`):
  - `baseline/oracle` (`baseline`): **100.0%** (108/108)
  - `baseline/text_only` (`baseline`): **1.9%** (2/108) — confirms tasks cannot be solved from question text alone
  - `baseline/ocr_only` (`baseline`): **12.0%** (13/108) — confirms extracted OCR text without visual geometry fails
  - `baseline/always_abstain` (`baseline`): **11.1%** (12/108)
  - `simulated/frontier_calibrated_vlm` (`simulated_dry_run`): **72.2%** (78/108)
  - `simulated/axis_naive_vlm` (`simulated_dry_run`): **39.8%** (43/108)
  - `simulated/ocr_heavy_vlm` (`simulated_dry_run`): **37.0%** (40/108)

> Note: `simulated/*` entries are explicitly tagged `simulated_dry_run` capability diagnostics for offline verification. Supply API keys in `.env` (see `.env.example`) and pass `--mode live` for live frontier VLM benchmarking.

## Repository Structure

```text
├── docs/
│   ├── TECHNICAL_REPORT.md          # Full architecture, methodology, & validation findings
│   └── DECK_GUIDE.md                # Slide-by-slide mapping for submission_deck_template.pptx
├── outputs/
│   ├── tasks/                       # 108 generated dashboards (PNG, spec JSON, layout JSON, task JSON)
│   ├── validation_report.json       # 108/108 gate results + counterfactual diffs
│   ├── mutation_report.json         # 357/357 verifier mutant kill evidence
│   ├── eval_results/                # Predictions & aggregated capability/tier/failure metrics
│   └── reports/                     # PNG charts, SUMMARY.md, and interactive inspector.html
├── src/finsight_vtf/
│   ├── schema.py                    # Pydantic data contracts
│   ├── generator.py                 # Procedural world-state generator (6 families, 3 tiers)
│   ├── renderer.py                  # Deterministic Matplotlib/Pillow renderer + LayoutRegistry
│   ├── synthesizer.py               # Independent algebraic oracle task & evidence synthesizer
│   ├── verifier.py                  # Deterministic typed scoring engine
│   ├── gates.py                     # Pixel/contrast/occlusion gates, counterfactuals & mutation tests
│   ├── providers.py                 # Pluggable HTTP adapters (OpenRouter, Gemini, OpenAI, Anthropic)
│   ├── evaluator.py                 # Baselines (oracle/text/ocr/abstain), dry-run & live runner
│   ├── reporter.py                  # Charts, Markdown report, and interactive HTML Task Inspector
│   └── cli.py                       # `vtf` CLI entry point
├── tests/
│   └── test_pipeline.py             # 24 unit, integration, counterfactual, and mutation tests
└── submission_deck_template.pptx    # Exported Hackathon submission slide template
```
