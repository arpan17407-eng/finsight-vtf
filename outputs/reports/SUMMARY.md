# FinSight-VTF — Validation & Evaluation Report

- **Total Generated Tasks**: 108
- **Validation Gates Passed**: 108 / 108
- **Verifier Mutation Kill Rate**: 100.0% (357/357 broken answers rejected)

## Model & Baseline Comparison

> Note: Profiles prefixed with `simulated/` represent `simulated_dry_run` capability diagnostics until live VLM API keys are supplied via `--mode live`.

| Model / Baseline | Mode | Overall Acc | Avg Score | Dual-Axis | Axis Traps | Cross-Panel | Legend Trace | Waterfall | Abstention |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline/oracle` | baseline | 100.0% | 1.000 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `baseline/text_only` | baseline | 1.9% | 0.086 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 11.1% |
| `baseline/ocr_only` | baseline | 12.0% | 0.133 | 5.6% | 0.0% | 33.3% | 16.7% | 0.0% | 16.7% |
| `baseline/always_abstain` | baseline | 11.1% | 0.111 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 66.7% |
| `simulated/frontier_calibrated_vlm` | simulated_dry_run | 54.6% | 0.563 | 61.1% | 50.0% | 72.2% | 55.6% | 50.0% | 38.9% |
| `simulated/axis_naive_vlm` | simulated_dry_run | 48.1% | 0.497 | 50.0% | 38.9% | 66.7% | 44.4% | 61.1% | 27.8% |
| `simulated/ocr_heavy_vlm` | simulated_dry_run | 38.9% | 0.404 | 55.6% | 16.7% | 61.1% | 38.9% | 33.3% | 27.8% |

## Generated Visual Artifacts

- [Pipeline Architecture Diagram](pipeline_architecture.png)
- [Capability Accuracy Breakdown](accuracy_by_family.png)
- [Difficulty Tier Degradation Curve](accuracy_by_tier.png)
- [Failure Mode Taxonomy](failure_taxonomy.png)
- [Interactive Visual Task Inspector](inspector.html)