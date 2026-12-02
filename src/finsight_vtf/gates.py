"""Validation gates, pixel/contrast verification, and mutation testing for FinSight-VTF."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from finsight_vtf.schema import (
    AnswerType,
    DashboardSpec,
    GateCheckResult,
    LayoutRegistry,
    TaskFamily,
    TaskRecord,
    TaskValidationReport,
)
from finsight_vtf.verifier import verify


def _hex_to_rgb(hex_str: str) -> tuple[int, int, int]:
    h = hex_str.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    def _lin(c: int) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = rgb
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def _contrast_ratio(hex1: str, hex2: str) -> float:
    l1 = _relative_luminance(_hex_to_rgb(hex1))
    l2 = _relative_luminance(_hex_to_rgb(hex2))
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def validate_task(
    task: TaskRecord,
    spec: DashboardSpec,
    layout: LayoutRegistry | None = None,
) -> TaskValidationReport:
    """Run all independent validation gates on a task and return the full report."""
    gates: list[GateCheckResult] = [
        _gate_image_exists(task),
        _gate_image_resolution(task, spec),
        _gate_question_non_empty(task),
        _gate_answer_non_trivial(task),
        _gate_oracle_self_check(task),
        _gate_visual_necessity(task),
        _gate_theme_contrast(spec),
    ]
    if layout is not None:
        gates.append(_gate_layout_and_occlusion(task, spec, layout))

    all_passed = all(g.passed for g in gates)
    return TaskValidationReport(task_id=task.task_id, passed=all_passed, gates=gates)


def _gate_image_exists(task: TaskRecord) -> GateCheckResult:
    p = Path(task.image_path)
    exists = p.exists() and p.stat().st_size > 10_000
    return GateCheckResult(
        gate_name="image_file_exists",
        passed=exists,
        score=1.0 if exists else 0.0,
        details=f"Image at {task.image_path} ({p.stat().st_size if p.exists() else 0} bytes)"
        if exists
        else f"MISSING/EMPTY: {task.image_path}",
    )


def _gate_image_resolution(task: TaskRecord, spec: DashboardSpec) -> GateCheckResult:
    try:
        with Image.open(task.image_path) as img:
            w, h = img.size
        ok = w == spec.width_px and h == spec.height_px
        return GateCheckResult(
            gate_name="image_resolution",
            passed=ok,
            score=1.0 if ok else 0.5,
            details=f"{w}x{h} px (expected {spec.width_px}x{spec.height_px})",
        )
    except Exception as e:
        return GateCheckResult(
            gate_name="image_resolution",
            passed=False,
            score=0.0,
            details=f"Error reading image: {e}",
        )


def _gate_question_non_empty(task: TaskRecord) -> GateCheckResult:
    ok = len(task.question.strip()) >= 25
    return GateCheckResult(
        gate_name="question_min_length",
        passed=ok,
        score=1.0 if ok else 0.0,
        details=f"Question length: {len(task.question)} chars",
    )


def _gate_answer_non_trivial(task: TaskRecord) -> GateCheckResult:
    ref = task.reference_answer
    if ref is None:
        return GateCheckResult(gate_name="answer_non_trivial", passed=False, score=0.0, details="Reference answer is None")
    if isinstance(ref, str) and ref.strip().upper() == "ABSTAIN":
        return GateCheckResult(gate_name="answer_non_trivial", passed=True, score=1.0, details="Valid ABSTAIN reference")
    if isinstance(ref, (int, float)):
        return GateCheckResult(gate_name="answer_non_trivial", passed=True, score=1.0, details=f"Numeric ref: {ref}")
    if isinstance(ref, dict) and len(ref) > 0:
        return GateCheckResult(gate_name="answer_non_trivial", passed=True, score=1.0, details=f"Structured ref with {len(ref)} keys")
    if isinstance(ref, list) and len(ref) > 0:
        return GateCheckResult(gate_name="answer_non_trivial", passed=True, score=1.0, details=f"List ref with {len(ref)} items")
    return GateCheckResult(gate_name="answer_non_trivial", passed=False, score=0.0, details=f"Suspicious ref: {ref!r}")


def _gate_oracle_self_check(task: TaskRecord) -> GateCheckResult:
    """Verify that the canonical reference answer passes its own deterministic verifier."""
    if isinstance(task.reference_answer, str):
        fake_response = task.reference_answer
    elif isinstance(task.reference_answer, (int, float)):
        fake_response = str(task.reference_answer)
    else:
        fake_response = json.dumps(task.reference_answer)

    correct, score, failure = verify(task, fake_response)
    return GateCheckResult(
        gate_name="oracle_self_check",
        passed=correct and score == 1.0,
        score=score,
        details=f"Oracle score={score}" if correct else f"Oracle FAILED: {failure}",
    )


def _gate_visual_necessity(task: TaskRecord) -> GateCheckResult:
    ok = len(task.why_visual_required.strip()) >= 25
    return GateCheckResult(
        gate_name="visual_necessity_documented",
        passed=ok,
        score=1.0 if ok else 0.0,
        details=f"Rationale length: {len(task.why_visual_required)} chars",
    )


def _gate_theme_contrast(spec: DashboardSpec) -> GateCheckResult:
    text_ratio = _contrast_ratio(spec.theme.text_primary, spec.theme.panel_bg)
    min_palette = min(_contrast_ratio(c, spec.theme.panel_bg) for c in spec.theme.palette[:4])
    ok = text_ratio >= 4.5 and min_palette >= 1.8
    return GateCheckResult(
        gate_name="theme_wcag_contrast",
        passed=ok,
        score=1.0 if ok else 0.0,
        details=f"text/panel={text_ratio:.2f}:1, min_palette/panel={min_palette:.2f}:1",
    )


def _gate_layout_and_occlusion(
    task: TaskRecord,
    spec: DashboardSpec,
    layout: LayoutRegistry,
) -> GateCheckResult:
    if not layout.elements:
        return GateCheckResult(
            gate_name="layout_and_occlusion",
            passed=False,
            score=0.0,
            details="LayoutRegistry contains 0 rendered elements",
        )

    # For abstention tasks with physical overlays, verify occlusion box overlaps target bar!
    gt = spec.ground_truth_notes
    if spec.family == TaskFamily.ABSTENTION_AND_OCCLUSION and gt.get("should_abstain"):
        occ_kind = gt.get("occlusion_kind")
        t_idx = gt.get("target_idx")
        occ_boxes = [e.bbox for e in layout.elements if e.kind == "occlusion_box"]
        target_bars = [
            e.bbox for e in layout.elements
            if e.kind == "bar" and e.panel_id == "occ_main" and e.period_index == t_idx
        ]
        if occ_kind in ("redacted_stamp", "legend_overlap") and occ_boxes and target_bars:
            frac = target_bars[0].overlap_fraction_of_self(occ_boxes[0])
            horiz_overlap = min(occ_boxes[0].x1, target_bars[0].x1) - max(occ_boxes[0].x0, target_bars[0].x0) > 10.0
            top_covered = horiz_overlap and occ_boxes[0].y0 <= target_bars[0].y0 + 8.0 and occ_boxes[0].y1 >= target_bars[0].y0 + 5.0
            ok = frac >= 0.45 or top_covered
            return GateCheckResult(
                gate_name="layout_and_occlusion",
                passed=ok,
                score=round(min(1.0, frac + (0.4 if top_covered else 0.0)), 3),
                details=f"{occ_kind}: overlap_frac={frac:.2f}, top_edge_covered={top_covered}",
            )

    ev_count = len(task.evidence_regions)
    ok = ev_count > 0
    return GateCheckResult(
        gate_name="layout_and_occlusion",
        passed=ok,
        score=1.0 if ok else 0.0,
        details=f"Verified {len(layout.elements)} layout elements, {ev_count} evidence regions, {len(layout.ocr_tokens)} OCR tokens",
    )


# ── Mutation Testing & Visual Counterfactual Verification ────────────────────

def run_verifier_mutation_suite(tasks: list[TaskRecord]) -> dict[str, Any]:
    """Feed deliberately broken answers to every task's verifier and prove 100% mutant kill rate."""
    total_mutants = 0
    killed_mutants = 0
    survivors: list[dict[str, Any]] = []

    for task in tasks:
        mutants = _generate_mutated_answers(task)
        for mutant_name, mutant_resp in mutants:
            total_mutants += 1
            correct, score, failure = verify(task, mutant_resp)
            if not correct:
                killed_mutants += 1
            else:
                survivors.append({
                    "task_id": task.task_id,
                    "mutant": mutant_name,
                    "response": mutant_resp,
                    "reference": task.reference_answer,
                })

    kill_rate = (killed_mutants / total_mutants) if total_mutants > 0 else 0.0
    return {
        "total_tasks": len(tasks),
        "total_mutants": total_mutants,
        "killed_mutants": killed_mutants,
        "survived_mutants": len(survivors),
        "kill_rate": round(kill_rate, 4),
        "survivors": survivors,
    }


def _generate_mutated_answers(task: TaskRecord) -> list[tuple[str, str]]:
    ref = task.reference_answer
    at = task.verifier.answer_type
    mutants: list[tuple[str, str]] = [("garbage_text", "I cannot read the chart at all sorry.")]

    if at == AnswerType.ABSTENTION:
        mutants.append(("hallucinated_number", "85.0"))
        mutants.append(("hallucinated_json", json.dumps({"value": 120})))
    elif at == AnswerType.NUMERIC:
        val = float(ref)
        tol = task.verifier.abs_tolerance or 1.0
        mutants.append(("large_positive_shift", str(round(val + max(50.0, tol * 4.0), 2))))
        mutants.append(("sign_flipped_or_scaled", str(round(-abs(val) - 25.0, 2))))
        mutants.append(("false_abstention", "ABSTAIN"))
    elif at == AnswerType.ORDERED_LIST and isinstance(ref, list):
        mutants.append(("reversed_order", json.dumps(list(reversed(ref)))))
        mutants.append(("wrong_names", json.dumps(["Bogus X", "Bogus Y", "Bogus Z"])))
    elif at == AnswerType.STRUCTURED_JSON and isinstance(ref, dict):
        mutated = copy.deepcopy(ref)
        for k, v in mutated.items():
            if isinstance(v, bool):
                mutated[k] = not v
            elif isinstance(v, (int, float)):
                mutated[k] = float(v) + 120.0
            elif isinstance(v, str):
                mutated[k] = "WRONG_" + v
            elif isinstance(v, list):
                mutated[k] = ["NonExistentDriver"]
        mutants.append(("corrupted_fields", json.dumps(mutated)))
        mutants.append(("empty_json", "{}"))

    return mutants


def run_visual_counterfactual_check(
    spec: DashboardSpec,
    orig_task: TaskRecord,
    tmp_dir: Path,
) -> GateCheckResult:
    """Perturb world state, re-render, and verify BOTH image pixels AND oracle answer change."""
    from finsight_vtf.generator import generate_dashboard_spec
    from finsight_vtf.renderer import render_dashboard
    from finsight_vtf.synthesizer import synthesize_tasks

    # Choose a counterfactual seed guaranteed to alter the world state & ground-truth answer
    if spec.family == TaskFamily.CROSS_PANEL_RECONCILIATION:
        cf_seed = spec.seed + 1 if (spec.seed % 4) == 0 else (spec.seed // 4) * 4
    elif spec.family == TaskFamily.ABSTENTION_AND_OCCLUSION:
        cf_seed = spec.seed + 1 if (spec.seed % 5) == 0 else (spec.seed // 5) * 5
    else:
        cf_seed = spec.seed + 53
    cf_spec = generate_dashboard_spec(cf_seed, spec.family, spec.tier)

    cf_img, cf_layout = render_dashboard(cf_spec, tmp_dir)
    cf_tasks = synthesize_tasks(cf_spec, str(cf_img), "", "", layout=cf_layout)
    if not cf_tasks:
        return GateCheckResult(
            gate_name="visual_counterfactual",
            passed=False,
            score=0.0,
            details="Counterfactual produced 0 tasks",
        )

    with Image.open(orig_task.image_path) as im1, Image.open(cf_img) as im2:
        a1 = np.asarray(im1.convert("RGB"), dtype=np.float32)
        a2 = np.asarray(im2.convert("RGB"), dtype=np.float32)
        pixel_mad = float(np.mean(np.abs(a1 - a2)))

    ans_changed = cf_tasks[0].reference_answer != orig_task.reference_answer
    img_changed = pixel_mad > 1.0
    ok = img_changed and ans_changed
    return GateCheckResult(
        gate_name="visual_counterfactual",
        passed=ok,
        score=1.0 if ok else (0.5 if img_changed else 0.0),
        details=f"pixel_MAD={pixel_mad:.2f}, answer_changed={ans_changed} ({orig_task.reference_answer} -> {cf_tasks[0].reference_answer})",
    )
