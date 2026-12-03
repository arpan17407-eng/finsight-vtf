# FinSight-VTF: Technical Report & Validation Documentation

Innodata AI Hackathon, Track 2: Visual Problem & Model Evaluation

Domain: Dense Quantitative & Financial Intelligence Dashboards

Team: Highest in the Room (Arpan)

---

## 1. Real-World Problem Statement & Practical Impact

**Core question:** Which visual capabilities matter most in real-world applications, and how can we reliably test whether frontier AI models possess them?

In investment banking, corporate FP&A, SEC filing review, equity research, and risk committee oversight, critical decisions rely on multi-panel quantitative dashboards exported as images, PDFs, or slide decks. Unlike natural-scene photos, financial dashboards pack dense geometric, typographic, and visual-state encodings into a single frame:

- Dual-axis magnitude mapping (bar revenue in $M vs. line operating margin in %)
- Non-linear or distorted Y-axis scales (truncated origins, inverted cost axes, base-10 log scales)
- Cross-panel numerical reconciliation (verifying whether a stacked chart matches a filed ledger table)
- Dense multi-series legend attribution (tracing color, marker and dash style across intersecting curves)
- Visual-state flags on waterfall bridges (hatched `////` pro-forma adjustments, thick red audit-flagged borders)
- Visual sufficiency and abstention under occlusion (detecting when a legend box, redaction stamp, clipped Y-axis, or missing legend entry makes an answer indeterminable)

### Why errors matter

A multimodal AI assistant deployed in financial audit or executive decision workflows fails badly when it:

- **Misattributes an axis,** confusing a 26% right-axis operating margin with a $260M left-axis revenue figure (a 10x error).
- **Falls for visual scale illusions,** reporting that a bar visually 4x taller on a truncated 80% to 100% axis reflects a 400% difference when the true gap is 11.6%.
- **Relies on OCR alone,** missing discrepancies between plotted stacked bar heights and filed table totals, or failing to exclude hatched pro-forma adjustments in an EBITDA bridge.
- **Hallucinates numbers behind occlusions,** inventing plausible financial metrics when a chart bar is redacted, legend-covered, or clipped beyond the axis range.

---

## 2. Visual Capability Taxonomy (6 Task Families)

| # | Family | Visual capability tested | Why text / OCR fails | Answer format |
|---|---|---|---|---|
| 1 | `dual_axis_cross_read` | Binding bar/line series to left vs. right Y-axes and cross-axis computation | No point value labels; OCR extracts numbers without axis-side geometry | NUMERIC |
| 2 | `axis_distortion_audit` | Detecting truncated origins, inverted axes (0 at top), and log10 scales | Bar pixel height conflicts with true axis tick magnitude | STRUCTURED_JSON |
| 3 | `cross_panel_reconciliation` | Summing visual stacked bar heights vs. a companion ledger table | The table reports consistent-looking numbers even when the plotted stack contradicts it | STRUCTURED_JSON |
| 4 | `dense_legend_series_tracing` | Matching legend swatches (color, marker, linestyle) across crossing curves | No inline data labels; curves cross several times before and after the checkpoint | ORDERED_LIST / NUMERIC |
| 5 | `visual_anomaly_and_waterfall` | Decoding fill hatching (`////` pro-forma) and red borders (audit flagged) | The driver table lists deltas without visual flag status | STRUCTURED_JSON |
| 6 | `abstention_and_occlusion` | Calibrated abstention (ABSTAIN) on occluded, clipped or unlabelled targets vs. answering clean controls | Requires geometric verification of occlusion or missing-legend ambiguity | ABSTENTION / NUMERIC |

### Controlled difficulty and realism tiers

- `tier_1_clean`: high-contrast light/editorial themes, moderate period counts (4 to 6), crisp 1600x1000 PNGs.
- `tier_2_dense`: higher series/period density (up to 8 periods and 5 crossing series), dark terminal and multi-panel palettes, tighter gridlines.
- `tier_3_degraded`: tier 2 structural complexity plus realistic document capture artifacts rendered with Pillow/NumPy: slight rotation skew (0.6 to 1.4 degrees), Gaussian defocus blur, uneven paper/camera illumination vignette, contrast compression, Gaussian scan noise, and lossy JPEG re-encoding artifacts.

---

## 3. Pipeline Architecture & Independent Ground-Truth Establishment

![Pipeline architecture](../outputs/reports/pipeline_architecture.png)

**Key principle:** reference answers are never produced by querying a multimodal model on the rendered image. FinSight-VTF uses a world-state-first oracle architecture:

1. **Deterministic world-state generator** (`src/finsight_vtf/generator.py`). From an integer seed, a task family and a difficulty tier, `generate_dashboard_spec()` builds a typed Pydantic `DashboardSpec` containing the exact underlying series values, axis scale rules, visual flags (`point_flags`), occlusion parameters, and `ground_truth_notes`.
2. **Pixel-accurate renderer and layout tracker** (`src/finsight_vtf/renderer.py`). `render_dashboard()` renders the `DashboardSpec` into an exact 1600x1000 PNG via Matplotlib Agg, applies optional tier 3 degradations via Pillow/NumPy, and records exact top-left pixel bounding boxes (`BBoxPx`) in a `LayoutRegistry` (`layout.json`) alongside the raw extracted `ocr_tokens`.
3. **Algebraic oracle task synthesizer** (`src/finsight_vtf/synthesizer.py`). `synthesize_tasks()` derives each question, canonical `reference_answer`, `VerifierSpec` (with tick-calibrated tolerances), and `evidence_regions` directly from the `DashboardSpec` and `LayoutRegistry`.
4. **Deterministic typed verifier** (`src/finsight_vtf/verifier.py`). Supports NUMERIC (absolute/relative tolerance), EXACT_STR, ORDERED_LIST, STRUCTURED_JSON (checking every required key across booleans, floats, strings and sets), and ABSTENTION.

---

## 4. Independent Validation & Mutation Testing Methodology

Every generated task passes independent post-render verification (`src/finsight_vtf/gates.py`) before acceptance:

- **Image and resolution gate** (`image_file_exists`, `image_resolution`): confirms a non-empty PNG with exact 1600x1000 dimensions.
- **Oracle self-check gate** (`oracle_self_check`): feeds the canonical `reference_answer` through `verifier.verify()` and asserts `correct=True`, `score=1.0`.
- **Theme WCAG contrast gate** (`theme_wcag_contrast`): computes relative luminance contrast ratios, verifying primary text vs. panel background at 4.5:1 or better and palette series contrast at 1.8:1 or better.
- **Layout and occlusion pixel gate** (`layout_and_occlusion`): verifies the `LayoutRegistry` contains rendered elements and evidence regions; for `redacted_stamp` and `legend_overlap` abstention tasks, verifies in pixel space that the occlusion overlay covers the target bar (`overlap_fraction >= 0.45` or `top_edge_covered=True`).
- **Visual counterfactual check** (`run_visual_counterfactual_check`): perturbs the world-state seed to flip conditions (for example `discrepancy_found: False -> True`, `90.0 -> ABSTAIN`, scale trap switches), re-renders the image, and verifies both `pixel_MAD > 1.0` and that the `reference_answer` changes.
- **Verifier mutation testing** (`run_verifier_mutation_suite`): feeds deliberately broken candidate answers (large numeric shifts, sign flips, reversed ordered lists, corrupted JSON booleans and fields, empty JSON, hallucinated numbers on abstention tasks, false abstention on readable controls) into `verify()` and requires a 100.0% mutant kill rate.

### Real bugs caught and fixed by validation during development

- **GridSpec tuple interpretation** (`renderer.py`): early rendering used `gs[r0:r1, c0:c1]` instead of `gs[r0:r0+rs, c0:c0+cs]` for (row, col, rowspan, colspan) slots; caught immediately by integration execution.
- **Inverted-axis bar baseline geometry** (`renderer.py`): Matplotlib's default `ax.bar()` plus `invert_yaxis()` hung bars downward from 0, making numerically larger bars look longer rather than shorter; fixed by anchoring inverted bars at `bottom=vmax`, rising upward by `val - vmax`.
- **Partial JSON key checking** (`synthesizer.py`): `cross_panel_reconciliation` initially listed only `["discrepancy_found"]` in `required_keys`, letting wrong period or `chart_total` guesses pass; fixed to verify all keys in `reference_answer`.
- **Incomplete `legend_overlap` coverage** (`renderer.py` and `gates.py`): the automated pixel gate caught seed 105, where a `legend_overlap` centered at 0.68 x height left the bar's top edge exposed (`overlap_frac=0.16`, `top_edge_covered=False`); fixed by centering the opaque legend overlay at the bar's top cap and adding horizontal intersection checks.
- **Process-of-elimination leak in `missing_legend_entry`** (`generator.py`): omitting only 1 of 3 legend entries allowed elimination deduction; fixed to omit 2 entries at once so attribution is genuinely impossible.
- **Dual-axis and companion panel label collisions** (`renderer.py`): visual inspection caught overlapping right-axis and companion-panel Y-labels plus dense X-axis labels; fixed with explicit panel spacing adjustments and automatic label rotation.

---

## 5. Validation & Evaluation Findings (108-Task Benchmark)

Command executed: `vtf run-all --seeds 100-105 --families all --tiers all --out outputs`

- **Dataset size:** 108 tasks (6 seeds x 6 families x 3 difficulty tiers)
- **Unit and integration tests (pytest):** 24 / 24 passed
- **Independent validation gates and counterfactuals:** 108 / 108 passed (100.0%)
- **Verifier mutation testing:** 357 / 357 broken answers rejected (100.0% kill rate, 0 survivors)
- **Determinism:** regenerating with the same seeds produced an identical manifest; only the `generated_at` timestamp differed.

### Quantitative results (756 evaluated predictions)

**Transparency note:** `baseline/*` entries are deterministic baselines executed against the generated tasks and `LayoutRegistry`. Entries prefixed with `simulated/` are `simulated_dry_run` capability profiles modeling documented multimodal failure patterns until live API keys are supplied with `--mode live`.

| Model / Baseline | Mode | Overall Acc | Avg Score | Dual-Axis | Axis Traps | Cross-Panel | Legend Trace | Waterfall | Abstention |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline/oracle` | baseline | 100.0% | 1.000 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `baseline/text_only` | baseline | 1.9% | 0.086 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 11.1% |
| `baseline/ocr_only` | baseline | 12.0% | 0.133 | 5.6% | 0.0% | 33.3% | 16.7% | 0.0% | 16.7% |
| `baseline/always_abstain` | baseline | 11.1% | 0.111 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 66.7% |
| `simulated/frontier_calibrated_vlm` | simulated_dry_run | 54.6% | 0.563 | 61.1% | 50.0% | 72.2% | 55.6% | 50.0% | 38.9% |
| `simulated/axis_naive_vlm` | simulated_dry_run | 48.1% | 0.497 | 50.0% | 38.9% | 66.7% | 44.4% | 61.1% | 27.8% |
| `simulated/ocr_heavy_vlm` | simulated_dry_run | 38.9% | 0.404 | 55.6% | 16.7% | 61.1% | 38.9% | 33.3% | 27.8% |

### Key analytical takeaways

1. **The tasks require the image.** A blind text-only baseline scores **1.9%**, and an OCR-only baseline that sees every rendered text token scores **12.0%** (0.0% on axis scale traps and waterfall visual flags).
2. **Blanket abstention does not win.** Always abstaining scores 11.1% overall: 66.7% on the abstention family and 0.0% on every other family.
3. **The harness separates capability profiles.** The calibrated profile scores 54.6% overall, the axis-naive profile 48.1% and the OCR-heavy profile 38.9%. On axis traps the axis-naive profile drops to 38.9% (calibrated: 50.0%) and the OCR-heavy profile to 16.7%, which shows the benchmark is sensitive to the weaknesses it was designed to expose.
4. **Difficulty tiers.** The accuracy-by-tier chart (`accuracy_by_tier.png`) shows each profile from clean to degraded images. Simulated profiles are hand-specified and not guaranteed to decline smoothly, so we draw no conclusion about real models from that curve.
5. **Failure mode concentration.** Across non-oracle evaluations the most frequent failures are `false_abstention` (96, equal to the number of tasks the always-abstain baseline gets wrong), `axis_scale_trap` (71), `visual_encoding_missed` (64), `legend_trace_confusion` (62), `dual_axis_mapping_error` (59), `cross_panel_reconciliation_miss` (48) and `overconfident_hallucination` (43). See `failure_taxonomy.png`.

The `simulated/` profiles validate the harness; they are not measurements of real models.

---

## 6. Running Live Frontier Multimodal Evaluation

Live multimodal evaluation adapters are built into `src/finsight_vtf/providers.py` (supporting OpenRouter, Google Gemini, OpenAI, and Anthropic with no external SDK dependencies). Example (model names are illustrative; check the provider's current model list):

```bash
# Configure an API key in .env or the environment (e.g. OPENROUTER_API_KEY)
uv run vtf evaluate --tasks-dir outputs/tasks --mode live \
  --models openrouter/google/gemini-2.5-pro,openrouter/openai/gpt-4.1,openrouter/anthropic/claude-sonnet-4 \
  --out outputs/eval_results_live

uv run vtf report --tasks-dir outputs/tasks --eval-dir outputs/eval_results_live --out outputs/reports_live
```

---

## 7. Declared Tools, Libraries & Models

- **Language and runtime:** Python 3.12 (`uv` package manager)
- **Libraries:** `matplotlib>=3.9`, `pillow>=10.4`, `numpy>=1.26`, `pydantic>=2.7`, `pytest>=8.0`
- **Live provider adapters implemented:** OpenRouter, Google Gemini REST API, OpenAI Chat Completions, Anthropic Messages API. Only the Gemini adapter was used, once, for the six-task live pilot in Section 9; the main 108-task run uses deterministic baselines and explicitly labeled simulated profiles.
- **Development assistance:** Built with Google Antigravity IDE and its built-in coding agent (Gemini). Claude (Anthropic chat assistant) was used for planning, review, and drafting the submission deck and documentation.

---

## 8. Limitations and Future Work

- Real-model evidence is limited to a six-task live pilot with one model (Section 9); the simulated profiles in Section 5 validate the harness only. Live evaluation is supported through API keys.
- All images are synthetic; real-world filings and screenshots may behave differently.
- Six task families and three tiers are a starting set. Future work: more families, more chart types and more providers.
- Failure-mode counts and simulated-profile outputs come from the committed run and are meant only to validate the harness.

---

## 9. Live Pilot: Gemini 3.5 Flash-Lite (6 tasks)

To check the harness end to end with a real model, we ran one live evaluation on a six-task subset (one task per family, `tier_1_clean`, seed 100) with `gemini/gemini-3.5-flash-lite`. The run used the same tasks, verifier and scoring as the offline baselines. Raw output: `outputs_live_subset/eval/predictions.json`.

| Family | Result | Score | Failure mode |
|---|---|---:|---|
| `abstention_and_occlusion` | correct | 1.0 | none |
| `axis_distortion_audit` | incorrect | 0.2 | `axis_scale_trap` |
| `cross_panel_reconciliation` | correct | 1.0 | none |
| `dense_legend_series_tracing` | correct | 1.0 | none |
| `dual_axis_cross_read` | correct | 1.0 | none |
| `visual_anomaly_and_waterfall` | incorrect | 0.0 | `visual_encoding_missed` |

Overall: 4 of 6 tasks correct.

- On the abstention-family task of this seed the target value was readable, and the model read it correctly (90). This pilot therefore does not test abstention under occlusion.
- It failed the axis distortion audit and the waterfall visual-flag task, the two families where the OCR-only baseline also scores 0.0%.
- **Caveat:** six tasks, one model, the clean tier and a single seed. This is a pilot that confirms the live pipeline works, not a statistically meaningful comparison. Free-tier request limits capped the run size.

### Additional limitations from the live pilot

- Real-model evidence is limited to this six-task pilot with one model; the simulated profiles in Section 5 validate the harness only. Larger live evaluations are future work.
- The live pilot did not include an occluded abstention task; testing a real model's abstention behaviour is future work.