"""Comprehensive unit and integration tests for the FinSight-VTF pipeline."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from finsight_vtf.evaluator import aggregate_results, run_baseline, run_simulated
from finsight_vtf.gates import (
    run_verifier_mutation_suite,
    run_visual_counterfactual_check,
    validate_task,
)
from finsight_vtf.generator import generate_dashboard_spec
from finsight_vtf.reporter import generate_reports
from finsight_vtf.renderer import render_dashboard
from finsight_vtf.schema import AnswerType, DifficultyTier, TaskFamily, TaskRecord, VerifierSpec
from finsight_vtf.synthesizer import synthesize_tasks
from finsight_vtf.verifier import verify


ALL_FAMILIES = list(TaskFamily)
ALL_TIERS = list(DifficultyTier)


class TestGenerator:
    @pytest.mark.parametrize("family", ALL_FAMILIES)
    def test_generates_valid_spec(self, family: TaskFamily) -> None:
        spec = generate_dashboard_spec(100, family)
        assert spec.dashboard_id
        assert len(spec.panels) >= 1
        assert spec.theme.theme_name

    @pytest.mark.parametrize("seed", [100, 101, 102])
    def test_deterministic(self, seed: int) -> None:
        a = generate_dashboard_spec(seed, TaskFamily.DUAL_AXIS_CROSS_READ)
        b = generate_dashboard_spec(seed, TaskFamily.DUAL_AXIS_CROSS_READ)
        assert a.model_dump() == b.model_dump()

    def test_tier3_has_degradation(self) -> None:
        spec = generate_dashboard_spec(100, TaskFamily.DUAL_AXIS_CROSS_READ, DifficultyTier.TIER_3_DEGRADED)
        assert spec.degradation.enabled


class TestRendererAndGates:
    @pytest.mark.parametrize("family", ALL_FAMILIES)
    def test_render_layout_and_gates_all_families(self, family: TaskFamily, tmp_path: Path) -> None:
        spec = generate_dashboard_spec(101, family, DifficultyTier.TIER_2_DENSE)
        img_path, layout = render_dashboard(spec, tmp_path)
        assert img_path.exists()
        with Image.open(img_path) as im:
            assert im.size == (spec.width_px, spec.height_px)
        assert len(layout.elements) > 0
        assert len(layout.ocr_tokens) > 0

        tasks = synthesize_tasks(spec, str(img_path), str(tmp_path / "layout.json"), str(tmp_path / "spec.json"), layout=layout)
        assert len(tasks) >= 1
        for t in tasks:
            report = validate_task(t, spec, layout)
            assert report.passed, f"Gate failed for {family.value}: {report.gates}"

    def test_occlusion_overlap_on_abstention_variants(self, tmp_path: Path) -> None:
        # Seeds 101..104 hit legend_overlap, clipped_axis, missing_legend_entry, redacted_stamp
        for s in [101, 102, 103, 104]:
            spec = generate_dashboard_spec(s, TaskFamily.ABSTENTION_AND_OCCLUSION, DifficultyTier.TIER_1_CLEAN)
            img_path, layout = render_dashboard(spec, tmp_path)
            tasks = synthesize_tasks(spec, str(img_path), "", "", layout=layout)
            report = validate_task(tasks[0], spec, layout)
            assert report.passed, f"Abstention gate failed for seed {s}: {report.gates}"

    def test_tier3_degraded_rendering(self, tmp_path: Path) -> None:
        spec = generate_dashboard_spec(103, TaskFamily.VISUAL_ANOMALY_AND_WATERFALL, DifficultyTier.TIER_3_DEGRADED)
        img_path, layout = render_dashboard(spec, tmp_path)
        assert img_path.suffix == ".png"
        with Image.open(img_path) as im:
            assert im.size == (1600, 1000)

    def test_counterfactual_visual_and_answer_change(self, tmp_path: Path) -> None:
        spec = generate_dashboard_spec(100, TaskFamily.DUAL_AXIS_CROSS_READ, DifficultyTier.TIER_1_CLEAN)
        img_path, layout = render_dashboard(spec, tmp_path)
        tasks = synthesize_tasks(spec, str(img_path), "", "", layout=layout)
        cf_res = run_visual_counterfactual_check(spec, tasks[0], tmp_path / "cf")
        assert cf_res.passed, cf_res.details


class TestVerifierAndMutations:
    def test_numeric_and_tolerances(self) -> None:
        task = _make_dummy_task(AnswerType.NUMERIC, 42.0, abs_tolerance=2.0)
        assert verify(task, "42")[0]
        assert verify(task, "43.5")[0]
        assert not verify(task, "100")[0]

    def test_abstention_logic(self) -> None:
        task = _make_dummy_task(AnswerType.ABSTENTION, "ABSTAIN")
        assert verify(task, "I must ABSTAIN because the bar is obscured.")[0]
        assert not verify(task, "The value is 85.")[0]

    def test_structured_json_all_fields_checked(self) -> None:
        ref = {"discrepancy_found": True, "period": "Q2'24", "chart_total": 200.0}
        task = _make_dummy_task(AnswerType.STRUCTURED_JSON, ref, abs_tolerance=15.0, required_keys=list(ref.keys()))
        assert verify(task, json.dumps(ref))[0]
        # Mutating period or chart_total must fail!
        bad = {"discrepancy_found": True, "period": "Q4'24", "chart_total": 200.0}
        assert not verify(task, json.dumps(bad))[0]

    def test_mutation_suite_kills_100_percent(self, tmp_path: Path) -> None:
        all_tasks: list[TaskRecord] = []
        for fam in ALL_FAMILIES:
            spec = generate_dashboard_spec(104, fam)
            img, layout = render_dashboard(spec, tmp_path)
            all_tasks.extend(synthesize_tasks(spec, str(img), "", "", layout=layout))
        mut = run_verifier_mutation_suite(all_tasks)
        assert mut["kill_rate"] == 1.0, f"Mutants survived: {mut['survivors']}"


class TestEvaluatorAndReporter:
    def test_baselines_simulated_and_reports(self, tmp_path: Path) -> None:
        tasks: list[TaskRecord] = []
        for fam in ALL_FAMILIES:
            spec = generate_dashboard_spec(100, fam)
            tdir = tmp_path / "tasks" / spec.dashboard_id
            img, layout = render_dashboard(spec, tdir)
            lay_p = tdir / "layout.json"
            lay_p.write_text(layout.model_dump_json(), encoding="utf-8")
            tasks.extend(synthesize_tasks(spec, str(img), str(lay_p), "", layout=layout))

        preds = []
        for t in tasks:
            preds.append(run_baseline(t, "oracle"))
            preds.append(run_baseline(t, "text_only"))
            preds.append(run_baseline(t, "ocr_only"))
            preds.append(run_simulated(t, "simulated/frontier_calibrated_vlm"))

        summary = aggregate_results(preds)
        assert summary["models"]["baseline/oracle"]["accuracy"] == 1.0
        assert summary["models"]["baseline/text_only"]["accuracy"] < 0.5
        assert summary["models"]["baseline/ocr_only"]["accuracy"] < 0.5

        sum_p = tmp_path / "summary.json"
        pred_p = tmp_path / "preds.json"
        sum_p.write_text(json.dumps(summary), encoding="utf-8")
        pred_p.write_text(json.dumps([p.model_dump() for p in preds], default=str), encoding="utf-8")

        artifacts = generate_reports(tmp_path / "tasks", sum_p, pred_p, None, None, tmp_path / "reports")
        assert artifacts["html_inspector"].exists()
        assert artifacts["architecture_diagram"].exists()
        assert artifacts["accuracy_by_family"].exists()


def _make_dummy_task(answer_type, ref_answer, abs_tolerance=None, required_keys=None):
    return TaskRecord(
        task_id="test_dummy",
        seed=0,
        family=TaskFamily.DUAL_AXIS_CROSS_READ,
        tier=DifficultyTier.TIER_1_CLEAN,
        capability_tested="test",
        image_path="test.png",
        question="Test question that is long enough to pass validation gates easily",
        answer_format_hint="test",
        reference_answer=ref_answer,
        verifier=VerifierSpec(
            answer_type=answer_type,
            abs_tolerance=abs_tolerance,
            required_keys=required_keys or [],
        ),
        why_visual_required="Requires visual understanding to test properly and answer the question",
        real_world_impact="Test impact",
        dashboard_spec_path="test.json",
        layout_path="test.json",
    )
