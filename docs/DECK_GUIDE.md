# Submission Deck Guide & Walkthrough Script

This guide maps the **FinSight-VTF** project directly onto the 11 slides of `submission_deck_template.pptx`, along with exact generated visual assets you can drop straight into each slide.

---

## Slide-by-Slide Content Mapping

### Slide 1 — Title Slide
- **Team Name:** *(Insert your team name)*
- **Problem Statement:** Track 2 — Visual Problem & Model Evaluation: *Which visual capabilities matter most in real-world applications—and how can we reliably test whether frontier AI models possess them?*
- **Team Leader Name:** *(Insert leader name)*
- **Project Title:** **FinSight-VTF**: Automated Visual Task Factory for Dense Quantitative & Financial Dashboards

### Slide 2 — Brief About the Idea
- Build an automated, seed-driven Python task factory that generates **synthetic multi-panel financial dashboards**, **reasoning questions**, and **algebraically verified ground-truth answers**.
- Tests **6 critical financial visual capabilities** (dual-axis mapping, axis scale traps, cross-panel reconciliation, crossing legend tracing, waterfall visual flags, and occlusion abstention) across **3 visual complexity & degradation tiers**.

### Slide 3 — Opportunity & USP
- **Why existing VQA benchmarks fall short:** Static public chart datasets suffer from test-set contamination, rely on single-panel charts where OCR + text priors get high scores, and rarely verify answerability or abstention calibration.
- **Our USP:**
  1. **Zero LLM in the ground-truth loop:** Answers come directly from the structured JSON world state (`DashboardSpec`), never guessed from pixels.
  2. **Anti-OCR & counterfactual guarantees:** OCR-only baseline scores just **12.0%** (text-only **1.9%**), while every task passes WCAG contrast, pixel-occlusion overlap, counterfactual re-rendering, and **100.0% verifier mutation testing (357/357 mutants killed)**.

### Slide 4 — List of Features & Visual Samples
- **Features:**
  - Procedural generator across 6 distinct capability families, 4 corporate/terminal themes, and 3 realism tiers (including scan skew, blur, vignette, and JPEG artifacts).
  - Pixel-accurate `LayoutRegistry` recording bounding boxes for bars, line points, KPI cards, tables, legends, and occlusion masks.
  - Typed deterministic verifier (`numeric`, `ordered_list`, `structured_json`, `abstention`) + pluggable live VLM adapters (OpenRouter, Gemini, OpenAI, Anthropic).
- **Drop-in Visuals:**
  - `outputs/tasks/dual_axis_cross_read_tier_1_clean_s100/dual_axis_cross_read_tier_1_clean_s100.png`
  - `outputs/tasks/visual_anomaly_and_waterfall_tier_1_clean_s100/visual_anomaly_and_waterfall_tier_1_clean_s100.png`
  - `outputs/tasks/abstention_and_occlusion_tier_3_degraded_s102/abstention_and_occlusion_tier_3_degraded_s102.png`

### Slide 5 — Process Flow Diagram
- **Drop-in Visual:** `outputs/reports/pipeline_architecture.png`
- **Flow:** Seeds → World-State `DashboardSpec` → Deterministic Renderer + `LayoutRegistry` → Oracle Synthesizer → 5-Gate Validator & Mutation Suite → Multi-Model Evaluator → Interactive HTML Inspector & Charts.

### Slide 6 — Web Dashboard / Interactive Inspector
- **Drop-in Visual:** Screenshot of `outputs/reports/inspector.html` opened in your browser (showing live family/tier filters, Evidence Bounding Box overlay toggle, Validation Gate badges, and model failure breakdowns).

### Slide 7 — Architecture Diagram & Technical Results
- **Drop-in Visuals:**
  - `outputs/reports/accuracy_by_family.png`
  - `outputs/reports/accuracy_by_tier.png`
  - `outputs/reports/failure_taxonomy.png`
- **Highlight Metrics (108-task benchmark):**
  - `108/108` validation & counterfactual pass rate
  - `357/357` (100.0%) verifier mutant kill rate
  - `100.0%` Oracle vs. `1.9%` Text-Only vs. `12.0%` OCR-Only

### Slide 8 — Technologies Used
- **Core Stack:** Python 3.12 (`uv`), Pydantic v2, Matplotlib, Pillow, NumPy, Pytest
- **Evaluation:** Zero-dependency HTTP adapters for OpenRouter, Google Gemini, OpenAI, Anthropic + deterministic `oracle`, `text_only`, `ocr_only`, and `always_abstain` baselines + interactive HTML/JS Task Inspector.

### Slide 9 — Estimated Implementation Cost
- **Generation & Validation Cost:** **\$0.00** (100% local deterministic Python rendering & algebraic oracle verification; ~25 seconds for 108 tasks).
- **Evaluation Cost:** Only inference tokens for evaluated VLMs during `--mode live` (~108 images × ~500 tokens/call).

### Slide 10 — Hackathon Deliverables Checklist
- **Runnable Source Code:** Clean `uv` Python package (`src/finsight_vtf/`) with single-command `vtf run-all` CLI.
- **Sample Outputs:** 108 validated task packages + images + `LayoutRegistry` in `outputs/tasks/`.
- **Validation Evidence:** `pytest` (24/24), `validation_report.json` (108/108 + counterfactuals), `mutation_report.json` (357/357 killed).
- **Technical Explanation:** `docs/TECHNICAL_REPORT.md` & `outputs/reports/SUMMARY.md`.
- **Interactive Demo:** `outputs/reports/inspector.html` + CLI walkthrough.

### Slide 11 — Closing / Q&A
- Repository summary & live demo link.

---

## 2-Minute Walkthrough Video Script

1. **[0:00–0:25] Problem & Why It Matters:** Show `dual_axis_cross_read_tier_1_clean_s100.png` and `axis_distortion_audit_tier_1_clean_s101.png` — explain why misreading dual axes, truncated/log/inverted scales, hatched pro-forma bars, or occluded bars causes high-stakes financial errors.
2. **[0:25–0:55] End-to-End Automated Pipeline (`vtf run-all`):** Run `uv run vtf run-all --seeds 100-105 --families all --tiers all --out outputs` in terminal; point out 108 generated dashboards, `108/108` validation gates + counterfactual checks, and `357/357` (100%) verifier mutation kill rate.
3. **[0:55–1:25] Interactive HTML Task Inspector:** Open `outputs/reports/inspector.html` in Chrome/Edge, filter by family (`abstention_and_occlusion`, `visual_anomaly_and_waterfall`), toggle **Evidence Bounding Boxes ON/OFF**, and show `text_only` (1.9%) and `ocr_only` (12.0%) failing while `oracle` scores 100.0%.
4. **[1:25–2:00] Diagnostic Insights & Live Readiness:** Show `accuracy_by_family.png`, `accuracy_by_tier.png`, and `failure_taxonomy.png`; show `--mode live` CLI syntax ready for frontier VLM keys in `.env`.
