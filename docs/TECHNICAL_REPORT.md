# FinSight-VTF: Technical Report & Validation Documentation

> **Innodata AI Hackathon — Track 2: Visual Problem & Model Evaluation**
> **Domain:** Dense Quantitative & Financial Intelligence Dashboards

---

## 1. Real-World Problem Statement & Practical Impact

**Core Question:** *Which visual capabilities matter most in real-world applications—and how can we reliably test whether frontier AI models possess them?*

In investment banking, corporate FP&A, SEC filing review, equity research, and risk committee oversight, critical decisions rely on **multi-panel quantitative dashboards** exported as images, PDFs, or slide decks. Unlike natural-scene photos, financial dashboards pack dense geometric, typographic, and visual-state encodings into a single frame:

- **Dual-axis magnitude mapping** (bar revenue in `$M` vs. line operating margin in `%`)
- **Non-linear or distorted Y-axis scales** (truncated origins, inverted cost axes, base-10 log scales)
- **Cross-panel numerical reconciliation** (verifying whether a stacked chart matches a filed ledger table)
- **Dense multi-series legend attribution** (tracing color + marker + dash style across intersecting curves)
- **Visual-state flags on waterfall bridges** (hatched `////` pro-forma adjustments, thick red audit-flagged borders)
- **Visual sufficiency & abstention under occlusion** (detecting when a legend box, redaction stamp, clipped Y-axis, or missing legend entry makes an answer indeterminable)

### Why Errors Matter
A multimodal AI assistant deployed in financial audit or executive decision workflows fails catastrophically when it:
1. **Misattributes an axis**, confusing a `26%` right-axis operating margin with a `$260M` left-axis revenue figure (`10×` error).
2. **Falls for visual scale illusions**, reporting that a bar visually `4×` taller on a truncated `80%–100%` axis reflects a `400%` difference when the true gap is `11.6%`.
3. **Relies on OCR alone**, missing discrepancies between plotted stacked bar heights and filed table totals or failing to exclude hatched pro-forma adjustments in an EBITDA bridge.
4. **Hallucinates numbers behind occlusions**, inventing plausible financial metrics when a chart bar is redacted, legend-covered, or clipped beyond the axis range.

---

## 2. Visual Capability Taxonomy (6 Substantive Task Families)

| # | Family (`TaskFamily`) | Visual Capability Tested | Why Text / OCR Fails | Answer Format |
|---|---|---|---|---|
| 1 | `dual_axis_cross_read` | Binding bar/line series to left vs. right Y-axes & cross-axis computation | No point value labels; OCR extracts numbers without axis-side geometry | `NUMERIC` |
| 2 | `axis_distortion_audit` | Detecting truncated origins, inverted axes (`0` at top), and `log10` scales | Bar pixel height conflicts with true axis tick magnitude | `STRUCTURED_JSON` |
| 3 | `cross_panel_reconciliation` | Summing visual stacked bar heights vs. companion ledger table | Table reports consistent-looking numbers even when plotted stack contradicts it | `STRUCTURED_JSON` |
| 4 | `dense_legend_series_tracing` | Matching legend swatches (color, marker, linestyle) across crossing curves | Zero inline data labels; curves cross multiple times before/after checkpoint | `ORDERED_LIST` / `NUMERIC` |
| 5 | `visual_anomaly_and_waterfall` | Decoding fill hatching (`////` Pro-Forma) & red borders (Audit Flagged) | Driver table lists deltas without visual flag status | `STRUCTURED_JSON` |
| 6 | `abstention_and_occlusion` | Calibrated abstention (`ABSTAIN`) on occluded/clipped/unlabelled targets vs. answering clean controls | Requires geometric verification of occlusion or missing-legend ambiguity | `ABSTENTION` / `NUMERIC` |

### Controlled Difficulty & Realism Tiers
- **`tier_1_clean`**: High-contrast light/editorial themes, moderate period counts (4–6), crisp 1600×1000 PNGs.
- **`tier_2_dense`**: Higher series/period density (up to 8 periods / 5 crossing series), dark terminal and multi-panel palettes, tighter gridlines.
- **`tier_3_degraded`**: Tier-2 structural complexity plus realistic document capture artifacts rendered via Pillow/NumPy: slight rotation skew (`±0.6°–1.4°`), Gaussian defocus blur, uneven paper/camera illumination vignette, contrast compression, Gaussian scan noise, and lossy JPEG re-encoding artifacts.

---

## 3. Pipeline Architecture & Independent Ground-Truth Establishment

![Pipeline Architecture](../outputs/reports/pipeline_architecture.png)

**Key Principle:** Reference answers are **never** produced by querying a multimodal model on the rendered image. Instead, FinSight-VTF uses a **World-State-First Oracle Architecture**:

1. **Deterministic World-State Generator (`src/finsight_vtf/generator.py`)**
   From an integer `seed`, `TaskFamily`, and `DifficultyTier`, `generate_dashboard_spec()` constructs a typed Pydantic `DashboardSpec` containing exact underlying series values, axis scale rules, visual flags (`point_flags`), occlusion parameters, and `ground_truth_notes`.
2. **Pixel-Accurate Renderer & Layout Tracker (`src/finsight_vtf/renderer.py`)**
   `render_dashboard()` renders the `DashboardSpec` into an exact `1600×1000` PNG via Matplotlib Agg, applies optional Tier-3 degradations via Pillow/NumPy, and records exact top-left pixel bounding boxes (`BBoxPx`) in `LayoutRegistry` (`layout.json`) alongside raw extracted `ocr_tokens`.
3. **Algebraic Oracle Task Synthesizer (`src/finsight_vtf/synthesizer.py`)**
   `synthesize_tasks()` derives each question, canonical `reference_answer`, `VerifierSpec` (with tick-calibrated tolerances), and `evidence_regions` directly from `DashboardSpec` + `LayoutRegistry`.
4. **Deterministic Typed Verifier (`src/finsight_vtf/verifier.py`)**
   Supports `NUMERIC` (absolute/relative tolerance), `EXACT_STR`, `ORDERED_LIST`, `STRUCTURED_JSON` (checking every required key across booleans, floats, strings, and sets), and `ABSTENTION`.

---

## 4. Independent Validation & Mutation Testing Methodology

Every generated task passes through **independent post-render verification (`src/finsight_vtf/gates.py`)** before acceptance:

1. **Image & Resolution Gate (`image_file_exists`, `image_resolution`)**: Confirms non-empty PNG matching exact `1600×1000` dimensions.
2. **Oracle Self-Check Gate (`oracle_self_check`)**: Feeds the canonical `reference_answer` through `verifier.verify()` and asserts `correct=True, score=1.0`.
3. **Theme WCAG Contrast Gate (`theme_wcag_contrast`)**: Computes relative luminance contrast ratios verifying primary text vs. panel background `≥ 4.5:1` and palette series contrast `≥ 1.8:1`.
4. **Layout & Occlusion Pixel Gate (`layout_and_occlusion`)**: Verifies `LayoutRegistry` contains rendered elements and evidence regions; for `redacted_stamp` and `legend_overlap` abstention tasks, mathematically verifies in pixel space that the occlusion overlay covers the target bar (`overlap_fraction >= 0.45` or `top_edge_covered=True`).
5. **Visual Counterfactual Check (`run_visual_counterfactual_check`)**: Perturbs the world-state seed to flip conditions (e.g., `discrepancy_found: False -> True`, `90.0 -> ABSTAIN`, scale trap switches), re-renders the image, and verifies BOTH `pixel_MAD > 1.0` AND `reference_answer` changes.
6. **Verifier Mutation Testing (`run_verifier_mutation_suite`)**: Systematically feeds deliberately broken candidate answers (large numeric shifts, sign flips, reversed ordered lists, corrupted JSON booleans/fields, empty JSON, hallucinated numbers on abstention tasks, false abstention on readable controls) into `verify()` and requires a **100.0% mutant kill rate**.

### Real Bugs Caught & Fixed by Validation During Development
1. **GridSpec Tuple Interpretation (`renderer.py`)**: Early rendering used `gs[r0:r1, c0:c1]` instead of `gs[r0:r0+rs, c0:c0+cs]` for `(row, col, rowspan, colspan)` slots, immediately caught by integration execution.
2. **Inverted-Axis Bar Baseline Geometry (`renderer.py`)**: Matplotlib's default `ax.bar()` + `invert_yaxis()` hung bars downward from `0`, making numerically larger bars look longer rather than shorter; fixed by anchoring inverted bars at `bottom=vmax` rising upward by `val - vmax`.
3. **Partial JSON Key Checking (`synthesizer.py`)**: `cross_panel_reconciliation` initially listed only `["discrepancy_found"]` in `required_keys`, letting wrong `period` or `chart_total` guesses pass; fixed to verify all keys in `reference_answer`.
4. **Incomplete `legend_overlap` Coverage (`renderer.py` + `gates.py`)**: Automated pixel gate caught `seed 105` where `legend_overlap` centered at `0.68 × height` left the bar's top edge exposed (`overlap_frac=0.16, top_edge_covered=False`); fixed by centering the opaque legend overlay at the bar's top cap and adding horizontal intersection checks.
5. **Process-of-Elimination Leak in `missing_legend_entry` (`generator.py`)**: Omitting only 1 of 3 legend entries allowed elimination deduction; fixed to omit 2 entries simultaneously so attribution is genuinely impossible.
6. **Dual-Axis / Companion Panel Label Collisions (`renderer.py`)**: Visual inspection caught overlapping right-axis and companion-panel Y-labels plus dense X-axis labels; fixed via explicit panel spacing adjustments and automatic label rotation.

---

## 5. Validation & Evaluation Findings (108-Task Benchmark)

Command executed: `vtf run-all --seeds 100-105 --families all --tiers all --out outputs`
- **Dataset Size:** **108 tasks** (6 seeds × 6 families × 3 difficulty tiers)
- **Unit & Integration Tests (`pytest`):** **24 / 24 passed**
- **Independent Validation Gates + Counterfactuals:** **108 / 108 passed (100.0%)**
- **Verifier Mutation Testing:** **357 / 357 broken answers rejected (100.0% kill rate, 0 survivors)**

### Quantitative Results (756 Evaluated Predictions)

> **Transparency Note:** `baseline/*` models are deterministic real baselines executed against the generated tasks and `LayoutRegistry`. Models prefixed with `simulated/` are `simulated_dry_run` capability profiles modeling documented multimodal failure patterns until live API keys are supplied with `--mode live`.

| Model / Baseline | Mode | Overall Acc | Avg Score | Dual-Axis | Axis Traps | Cross-Panel | Legend Trace | Waterfall | Abstention |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline/oracle` | `baseline` | **100.0%** | 1.000 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `baseline/text_only` | `baseline` | **1.9%** | 0.086 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 11.1% |
| `baseline/ocr_only` | `baseline` | **12.0%** | 0.137 | 11.1% | 0.0% | 33.3% | 11.1% | 0.0% | 16.7% |
| `baseline/always_abstain` | `baseline` | **11.1%** | 0.111 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 66.7% |
| `simulated/frontier_calibrated_vlm` | `simulated_dry_run` | **72.2%** | 0.738 | 88.9% | 66.7% | 77.8% | 50.0% | 77.8% | 72.2% |
| `simulated/axis_naive_vlm` | `simulated_dry_run` | **39.8%** | 0.410 | 50.0% | 22.2% | 55.6% | 44.4% | 50.0% | 16.7% |
| `simulated/ocr_heavy_vlm` | `simulated_dry_run` | **37.0%** | 0.392 | 38.9% | 16.7% | 72.2% | 22.2% | 44.4% | 27.8% |

### Key Analytical Takeaways
1. **Visual Necessity Proven Empirically:** Blind text guessing achieves **1.9%**, and a simulated OCR-only pipeline with access to all rendered text tokens achieves only **12.0%** (`0.0%` on axis scale traps and waterfall visual flags), proving tasks require true geometric and visual-state grounding.
2. **Difficulty Tier Sensitivity:** In the calibrated dry-run profile, accuracy drops sharply from **91.7%** (`tier_1_clean`) to **63.9%** (`tier_2_dense`) and **61.1%** (`tier_3_degraded`), highlighting sensitivity to visual clutter, crossing curves, and scan/JPEG degradation.
3. **Failure Mode Concentration:** Non-oracle errors concentrate on `axis_scale_trap` (71), `legend_trace_confusion` (67), `visual_encoding_missed` (59), `dual_axis_mapping_error` (56), `cross_panel_reconciliation_miss` (47), and `overconfident_hallucination` (46), plus `false_abstention` (96) on naive abstainers.

---

## 6. Running Live Frontier Multimodal Evaluation

Live multimodal evaluation adapters are built into `src/finsight_vtf/providers.py` (supporting **OpenRouter**, **Google Gemini**, **OpenAI**, and **Anthropic** with zero external SDK dependencies):

```bash
# Configure API key in .env or environment (e.g. OPENROUTER_API_KEY)
uv run vtf evaluate --tasks-dir outputs/tasks --mode live \
  --models openrouter/google/gemini-2.5-pro,openrouter/openai/gpt-4.1,openrouter/anthropic/claude-sonnet-4 \
  --out outputs/eval_results_live

uv run vtf report --tasks-dir outputs/tasks --eval-dir outputs/eval_results_live --out outputs/reports_live
```

---

## 7. Declared Tools, Libraries & Models

- **Language & Runtime:** Python 3.12 (`uv` package manager)
- **Libraries:** `matplotlib>=3.9`, `pillow>=10.4`, `numpy>=1.26`, `pydantic>=2.7`, `pytest>=8.0`
- **Live Provider Adapters Implemented:** OpenRouter, Google Gemini REST API, OpenAI Chat Completions, Anthropic Messages API (none invoked during offline run; dry-run uses deterministic baselines and explicitly labeled simulated profiles).
- **Development Assistance:** Built and verified with AI coding assistance in Antigravity.
