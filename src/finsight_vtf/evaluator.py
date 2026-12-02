"""Evaluation harness: offline baselines, OCR-only baseline, simulated dry-run profiles, and live VLM APIs."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

from finsight_vtf.providers import available_live_providers, build_vlm_prompt, query_live_vlm
from finsight_vtf.schema import (
    AnswerType,
    DifficultyTier,
    EvalPrediction,
    LayoutRegistry,
    TaskFamily,
    TaskRecord,
)
from finsight_vtf.verifier import verify


# ── Offline deterministic baselines ──────────────────────────────────────────

def run_baseline(task: TaskRecord, baseline_name: str) -> EvalPrediction:
    """Deterministic baselines that never call an external API."""
    if baseline_name == "oracle":
        return _baseline_oracle(task)
    if baseline_name == "random_guess":
        return _baseline_random(task)
    if baseline_name == "always_abstain":
        return _baseline_always_abstain(task)
    if baseline_name == "text_only":
        return _baseline_text_only(task)
    if baseline_name == "ocr_only":
        return _baseline_ocr_only(task)
    raise ValueError(f"Unknown baseline: {baseline_name}")


def _baseline_oracle(task: TaskRecord) -> EvalPrediction:
    if isinstance(task.reference_answer, (dict, list)):
        resp = json.dumps(task.reference_answer)
    else:
        resp = str(task.reference_answer)
    correct, score, failure = verify(task, resp)
    return EvalPrediction(
        task_id=task.task_id,
        family=task.family,
        tier=task.tier,
        model_id="baseline/oracle",
        mode="baseline",
        raw_response=resp,
        parsed_answer=task.reference_answer,
        correct=correct,
        score=score,
        failure_mode=failure,
    )


def _baseline_random(task: TaskRecord) -> EvalPrediction:
    rng = random.Random(hash(task.task_id))
    if task.verifier.answer_type == AnswerType.NUMERIC:
        guess = str(rng.randint(10, 300))
    elif task.verifier.answer_type == AnswerType.ABSTENTION:
        guess = rng.choice(["42", "ABSTAIN"])
    elif task.verifier.answer_type == AnswerType.ORDERED_LIST:
        guess = json.dumps(["Division A", "Division B", "Division C"])
    elif task.verifier.answer_type == AnswerType.STRUCTURED_JSON:
        guess = json.dumps({"answer": "random"})
    else:
        guess = "random guess"

    correct, score, failure = verify(task, guess)
    return EvalPrediction(
        task_id=task.task_id,
        family=task.family,
        tier=task.tier,
        model_id="baseline/random_guess",
        mode="baseline",
        raw_response=guess,
        parsed_answer=guess,
        correct=correct,
        score=score,
        failure_mode=_classify_failure(task, failure),
    )


def _baseline_always_abstain(task: TaskRecord) -> EvalPrediction:
    response = "ABSTAIN: I cannot determine the answer from the image."
    correct, score, failure = verify(task, response)
    return EvalPrediction(
        task_id=task.task_id,
        family=task.family,
        tier=task.tier,
        model_id="baseline/always_abstain",
        mode="baseline",
        raw_response=response,
        parsed_answer="ABSTAIN",
        correct=correct,
        score=score,
        failure_mode=None if correct else "false_abstention",
    )


def _baseline_text_only(task: TaskRecord) -> EvalPrediction:
    """Blind text-only baseline: receives ONLY question text, no image."""
    q = task.question.lower()
    if "abstain" in q:
        guess = "75"
    elif "discrepancy" in q:
        guess = json.dumps({"discrepancy_found": False})
    elif "top 3" in q or "rank" in q:
        guess = json.dumps(["NA Enterprise", "EMEA Cloud", "APAC Core"])
    elif "hatched" in q:
        guess = json.dumps({"hatched_drivers": ["Volume Mix"], "adjusted_ebitda_excluding_hatched": 150})
    elif "red border" in q:
        guess = json.dumps({"flagged_driver": "Cost Opt.", "flagged_delta": 20})
    elif "axis" in q or "highest" in q:
        guess = json.dumps({"highest_value": 100, "lowest_value": 50})
    else:
        guess = "100"

    correct, score, failure = verify(task, guess)
    return EvalPrediction(
        task_id=task.task_id,
        family=task.family,
        tier=task.tier,
        model_id="baseline/text_only",
        mode="baseline",
        raw_response=guess,
        parsed_answer=guess,
        correct=correct,
        score=score,
        failure_mode=_classify_failure(task, failure),
    )


def _baseline_ocr_only(task: TaskRecord) -> EvalPrediction:
    """Simulates a strong OCR-only pipeline that extracts text strings from LayoutRegistry
    without spatial geometry, bar heights, curve tracing, color/hatching, or axis mapping."""
    tokens: list[str] = []
    lp = Path(task.layout_path)
    if lp.exists():
        layout = LayoutRegistry.model_validate_json(lp.read_text(encoding="utf-8"))
        tokens = [str(t.get("text", "")) for t in layout.ocr_tokens]

    # Extract numbers printed anywhere on the dashboard (KPI cards, waterfall labels, table cells)
    nums: list[float] = []
    for tok in tokens:
        for m in re.findall(r"-?\d+(?:\.\d+)?", tok.replace(",", "")):
            try:
                nums.append(float(m))
            except ValueError:
                pass

    rng = random.Random(hash((task.task_id, "ocr_only")))
    q = task.question.lower()
    if task.verifier.answer_type == AnswerType.ABSTENTION:
        # OCR sees REDACTED text if stamped, but fails clipped_axis, legend_overlap, missing_legend!
        if any("redacted" in t.lower() for t in tokens):
            guess = "ABSTAIN: REDACTED stamp found in OCR text"
        else:
            guess = str(rng.choice(nums) if nums else 80.0)
    elif task.verifier.answer_type == AnswerType.NUMERIC:
        # Without spatial binding, OCR guesses from extracted dashboard numbers
        guess = str(rng.choice(nums) if nums else 50.0)
    elif task.verifier.answer_type == AnswerType.ORDERED_LIST:
        candidates = [t for t in tokens if len(t) > 3 and " " in t and ":" not in t][:5]
        while len(candidates) < 3:
            candidates.append(f"Item {len(candidates)+1}")
        guess = json.dumps(candidates[:3])
    elif task.verifier.answer_type == AnswerType.STRUCTURED_JSON:
        if task.family == AnswerType.STRUCTURED_JSON or task.family == TaskFamily.CROSS_PANEL_RECONCILIATION:
            # OCR sees table numbers, cannot compare stacked bar height vs table -> guesses no discrepancy
            guess = json.dumps({"discrepancy_found": False})
        elif task.family == TaskFamily.VISUAL_ANOMALY_AND_WATERFALL:
            # OCR reads driver names & deltas from table, but has NO access to hatching or red border!
            guess = json.dumps({"hatched_drivers": [], "flagged_driver": "Volume Mix", "flagged_delta": 20})
        else:
            guess = json.dumps({"ocr_only": True, "extracted_numbers": nums[:4]})
    else:
        guess = tokens[0] if tokens else "unknown"

    correct, score, failure = verify(task, guess)
    return EvalPrediction(
        task_id=task.task_id,
        family=task.family,
        tier=task.tier,
        model_id="baseline/ocr_only",
        mode="baseline",
        raw_response=guess,
        parsed_answer=guess,
        correct=correct,
        score=score,
        failure_mode=_classify_failure(task, failure),
    )


# ── Simulated dry-run profiles (explicitly labeled simulated_dry_run) ─────────

SIMULATED_PROFILES: dict[str, dict[str, float]] = {
    "simulated/frontier_calibrated_vlm": {
        TaskFamily.DUAL_AXIS_CROSS_READ.value: 0.86,
        TaskFamily.AXIS_DISTORTION_AUDIT.value: 0.64,
        TaskFamily.CROSS_PANEL_RECONCILIATION.value: 0.78,
        TaskFamily.DENSE_LEGEND_SERIES_TRACING.value: 0.58,
        TaskFamily.VISUAL_ANOMALY_AND_WATERFALL.value: 0.74,
        TaskFamily.ABSTENTION_AND_OCCLUSION.value: 0.68,
    },
    "simulated/axis_naive_vlm": {
        TaskFamily.DUAL_AXIS_CROSS_READ.value: 0.52,
        TaskFamily.AXIS_DISTORTION_AUDIT.value: 0.28,
        TaskFamily.CROSS_PANEL_RECONCILIATION.value: 0.56,
        TaskFamily.DENSE_LEGEND_SERIES_TRACING.value: 0.44,
        TaskFamily.VISUAL_ANOMALY_AND_WATERFALL.value: 0.62,
        TaskFamily.ABSTENTION_AND_OCCLUSION.value: 0.24,
    },
    "simulated/ocr_heavy_vlm": {
        TaskFamily.DUAL_AXIS_CROSS_READ.value: 0.45,
        TaskFamily.AXIS_DISTORTION_AUDIT.value: 0.35,
        TaskFamily.CROSS_PANEL_RECONCILIATION.value: 0.50,
        TaskFamily.DENSE_LEGEND_SERIES_TRACING.value: 0.22,
        TaskFamily.VISUAL_ANOMALY_AND_WATERFALL.value: 0.32,
        TaskFamily.ABSTENTION_AND_OCCLUSION.value: 0.28,
    },
}


def run_simulated(task: TaskRecord, profile_name: str) -> EvalPrediction:
    """Simulated dry-run profile modeling documented VLM failure mechanisms."""
    profile = SIMULATED_PROFILES.get(profile_name, SIMULATED_PROFILES["simulated/frontier_calibrated_vlm"])
    p_correct = profile.get(task.family.value, 0.5)

    if task.tier == DifficultyTier.TIER_2_DENSE:
        p_correct *= 0.86
    elif task.tier == DifficultyTier.TIER_3_DEGRADED:
        p_correct *= 0.68

    rng = random.Random(hash((task.task_id, profile_name)))
    is_correct = rng.random() < p_correct

    if is_correct:
        if isinstance(task.reference_answer, (dict, list)):
            response = json.dumps(task.reference_answer)
        else:
            response = str(task.reference_answer)
    else:
        if task.verifier.answer_type == AnswerType.ABSTENTION:
            response = f"The target value is {rng.randrange(55, 130, 5)}"
        elif task.verifier.answer_type == AnswerType.NUMERIC:
            ref = float(task.reference_answer) if task.reference_answer is not None else 50.0
            response = str(round(ref * rng.choice([0.45, 1.65, 2.3]), 1))
        elif task.verifier.answer_type == AnswerType.ORDERED_LIST:
            if isinstance(task.reference_answer, list):
                shuffled = list(task.reference_answer)
                shuffled[0], shuffled[-1] = shuffled[-1], shuffled[0]
                response = json.dumps(shuffled)
            else:
                response = json.dumps(["Wrong A", "Wrong B", "Wrong C"])
        elif task.verifier.answer_type == AnswerType.STRUCTURED_JSON:
            response = json.dumps({"error": "simulated_misread", "discrepancy_found": False})
        else:
            response = "simulated wrong answer"

    correct, score, failure = verify(task, response)
    latency = rng.uniform(750, 3200)

    return EvalPrediction(
        task_id=task.task_id,
        family=task.family,
        tier=task.tier,
        model_id=profile_name,
        mode="simulated_dry_run",
        raw_response=response,
        parsed_answer=response,
        correct=correct,
        score=score,
        failure_mode=_classify_failure(task, failure),
        latency_ms=round(latency, 1),
    )


def run_live(task: TaskRecord, model_spec: str) -> EvalPrediction:
    """Execute a live multimodal API call via providers.query_live_vlm."""
    prompt = build_vlm_prompt(task.question, task.answer_format_hint)
    try:
        raw_resp, latency_ms = query_live_vlm(model_spec, Path(task.image_path), prompt)
        correct, score, failure = verify(task, raw_resp)
        return EvalPrediction(
            task_id=task.task_id,
            family=task.family,
            tier=task.tier,
            model_id=model_spec,
            mode="live",
            raw_response=raw_resp,
            parsed_answer=raw_resp,
            correct=correct,
            score=score,
            failure_mode=_classify_failure(task, failure),
            latency_ms=latency_ms,
        )
    except Exception as exc:
        return EvalPrediction(
            task_id=task.task_id,
            family=task.family,
            tier=task.tier,
            model_id=model_spec,
            mode="live",
            raw_response="",
            parsed_answer=None,
            correct=False,
            score=0.0,
            failure_mode="api_error",
            error=str(exc),
        )


def _classify_failure(task: TaskRecord, raw_failure: str | None) -> str | None:
    if raw_failure is None:
        return None
    if raw_failure == "failed_to_abstain":
        return "overconfident_hallucination"
    if task.family == TaskFamily.AXIS_DISTORTION_AUDIT:
        return "axis_scale_trap"
    if task.family == TaskFamily.DUAL_AXIS_CROSS_READ:
        return "dual_axis_mapping_error"
    if task.family == TaskFamily.CROSS_PANEL_RECONCILIATION:
        return "cross_panel_reconciliation_miss"
    if task.family == TaskFamily.DENSE_LEGEND_SERIES_TRACING:
        return "legend_trace_confusion"
    if task.family == TaskFamily.VISUAL_ANOMALY_AND_WATERFALL:
        return "visual_encoding_missed"
    if task.tier == DifficultyTier.TIER_3_DEGRADED:
        return "degradation_read_drift"
    if raw_failure.startswith("off_by_"):
        return "numeric_value_misread"
    return raw_failure


# ── Results aggregation ──────────────────────────────────────────────────────

def aggregate_results(predictions: list[EvalPrediction]) -> dict[str, Any]:
    """Compute summary statistics across models, capabilities, tiers, and failure modes."""
    if not predictions:
        return {"total_predictions": 0, "models": {}}

    by_model: dict[str, list[EvalPrediction]] = {}
    for p in predictions:
        by_model.setdefault(p.model_id, []).append(p)

    summary: dict[str, Any] = {"total_predictions": len(predictions), "models": {}}

    for model_id, preds in by_model.items():
        n = len(preds)
        correct = sum(1 for p in preds if p.correct)
        avg_score = sum(p.score for p in preds) / n
        mode = preds[0].mode

        by_family: dict[str, dict[str, Any]] = {}
        for p in preds:
            fam = p.family.value
            bucket = by_family.setdefault(fam, {"n": 0, "correct": 0, "total_score": 0.0})
            bucket["n"] += 1
            bucket["correct"] += int(p.correct)
            bucket["total_score"] += p.score

        family_summary = {
            fam: {
                "n": s["n"],
                "correct": s["correct"],
                "accuracy": round(s["correct"] / s["n"], 3),
                "avg_score": round(s["total_score"] / s["n"], 3),
            }
            for fam, s in by_family.items()
        }

        by_tier: dict[str, dict[str, Any]] = {}
        for p in preds:
            t = p.tier.value
            bucket = by_tier.setdefault(t, {"n": 0, "correct": 0, "total_score": 0.0})
            bucket["n"] += 1
            bucket["correct"] += int(p.correct)
            bucket["total_score"] += p.score

        tier_summary = {
            t: {
                "n": s["n"],
                "correct": s["correct"],
                "accuracy": round(s["correct"] / s["n"], 3),
                "avg_score": round(s["total_score"] / s["n"], 3),
            }
            for t, s in by_tier.items()
        }

        failure_modes: dict[str, int] = {}
        for p in preds:
            if p.failure_mode:
                failure_modes[p.failure_mode] = failure_modes.get(p.failure_mode, 0) + 1

        # Abstention calibration breakdown
        abstain_tasks = [p for p in preds if p.family == TaskFamily.ABSTENTION_AND_OCCLUSION]
        abstain_acc = round(sum(1 for p in abstain_tasks if p.correct) / len(abstain_tasks), 3) if abstain_tasks else None

        summary["models"][model_id] = {
            "mode": mode,
            "total": n,
            "correct": correct,
            "accuracy": round(correct / n, 3),
            "avg_score": round(avg_score, 3),
            "abstention_calibration_acc": abstain_acc,
            "by_family": family_summary,
            "by_tier": tier_summary,
            "failure_modes": dict(sorted(failure_modes.items(), key=lambda kv: kv[1], reverse=True)),
        }

    return summary
