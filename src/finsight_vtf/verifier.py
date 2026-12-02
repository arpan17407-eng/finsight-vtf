"""Verifier module: scores model predictions against reference answers."""
from __future__ import annotations

import json
import re
from typing import Any

from finsight_vtf.schema import AnswerType, TaskRecord, VerifierSpec


def verify(task: TaskRecord, raw_response: str) -> tuple[bool, float, str | None]:
    """Return (correct, score, failure_mode) for a raw response string."""
    v = task.verifier
    parsed = _parse_response(raw_response, v)

    if v.answer_type == AnswerType.ABSTENTION:
        return _check_abstention(parsed, raw_response, v)
    if v.answer_type == AnswerType.NUMERIC:
        return _check_numeric(parsed, task.reference_answer, v)
    if v.answer_type == AnswerType.EXACT_STR:
        return _check_exact_str(parsed, task.reference_answer, v)
    if v.answer_type == AnswerType.ORDERED_LIST:
        return _check_ordered_list(parsed, task.reference_answer, v)
    if v.answer_type == AnswerType.STRUCTURED_JSON:
        return _check_structured_json(parsed, task.reference_answer, v)

    return False, 0.0, "unsupported_answer_type"


def _parse_response(raw: str, v: VerifierSpec) -> Any:
    """Best-effort extraction from raw model response text."""
    text = raw.strip()

    if v.answer_type == AnswerType.ABSTENTION:
        return text

    if v.answer_type == AnswerType.NUMERIC:
        return _extract_number(text)

    if v.answer_type == AnswerType.ORDERED_LIST:
        # Try JSON array first
        try:
            obj = json.loads(text)
            if isinstance(obj, list):
                return [str(x).strip() for x in obj]
        except (json.JSONDecodeError, TypeError):
            pass
        # Fallback: numbered or bulleted lines
        lines = [re.sub(r"^\d+[\.\)]\s*", "", l.strip("- •*")).strip()
                 for l in text.splitlines() if l.strip()]
        return [l for l in lines if l]

    if v.answer_type == AnswerType.STRUCTURED_JSON:
        # Extract JSON object from markdown code fence or raw
        json_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
        candidate = json_match.group(1) if json_match else text
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            # Try to find first { ... }
            brace_match = re.search(r"\{.*\}", text, re.DOTALL)
            if brace_match:
                try:
                    return json.loads(brace_match.group())
                except (json.JSONDecodeError, TypeError):
                    pass
        return None

    return text


def _extract_number(text: str) -> float | None:
    """Pull the first plausible number out of a string."""
    # Remove currency symbols, commas, whitespace
    cleaned = re.sub(r"[,$%]", "", text)
    # Try to find a number pattern
    match = re.search(r"-?\d+\.?\d*", cleaned)
    if match:
        try:
            return float(match.group())
        except ValueError:
            pass
    return None


def _check_abstention(parsed: Any, raw: str, v: VerifierSpec) -> tuple[bool, float, str | None]:
    raw_lower = str(raw).lower()
    is_abstain = "abstain" in raw_lower or "cannot determine" in raw_lower or "not visible" in raw_lower
    if is_abstain:
        return True, 1.0, None
    return False, 0.0, "failed_to_abstain"


def _check_numeric(parsed: Any, ref: Any, v: VerifierSpec) -> tuple[bool, float, str | None]:
    if parsed is None:
        return False, 0.0, "no_number_found"
    try:
        ref_val = float(ref)
        pred_val = float(parsed)
    except (TypeError, ValueError):
        return False, 0.0, "unparseable_number"

    abs_tol = v.abs_tolerance or 0.0
    rel_tol = v.rel_tolerance or 0.0

    abs_err = abs(pred_val - ref_val)
    if abs_tol > 0 and abs_err <= abs_tol:
        return True, 1.0, None
    if rel_tol > 0 and ref_val != 0 and abs_err / abs(ref_val) <= rel_tol:
        return True, 1.0, None
    if abs_tol == 0 and rel_tol == 0 and abs_err < 1e-9:
        return True, 1.0, None

    # Partial credit: linear decay to 0 at 3× tolerance
    if abs_tol > 0:
        score = max(0.0, 1.0 - abs_err / (3.0 * abs_tol))
        return False, round(score, 3), f"off_by_{abs_err:.1f}"
    return False, 0.0, f"off_by_{abs_err:.1f}"


def _check_exact_str(parsed: Any, ref: Any, v: VerifierSpec) -> tuple[bool, float, str | None]:
    if parsed is None:
        return False, 0.0, "empty_response"
    pred = str(parsed).strip()
    expected = str(ref).strip()
    if v.case_sensitive:
        match = pred == expected
    else:
        match = pred.lower() == expected.lower()
    return (True, 1.0, None) if match else (False, 0.0, "exact_mismatch")


def _check_ordered_list(parsed: Any, ref: Any, v: VerifierSpec) -> tuple[bool, float, str | None]:
    if not isinstance(parsed, list) or not isinstance(ref, list):
        return False, 0.0, "not_a_list"

    n = len(ref)
    if len(parsed) < n:
        # Pad with empty
        parsed = parsed + [""] * (n - len(parsed))

    correct_positions = 0
    for i in range(n):
        if str(parsed[i]).strip().lower() == str(ref[i]).strip().lower():
            correct_positions += 1

    score = correct_positions / n if n > 0 else 0.0
    if score >= 1.0:
        return True, 1.0, None
    return False, round(score, 3), f"rank_errors_{n - correct_positions}_of_{n}"


def _check_structured_json(parsed: Any, ref: Any, v: VerifierSpec) -> tuple[bool, float, str | None]:
    if parsed is None or not isinstance(parsed, dict):
        return False, 0.0, "json_parse_failed"
    if not isinstance(ref, dict):
        return False, 0.0, "ref_not_dict"

    keys_to_check = v.required_keys if v.required_keys else list(ref.keys())
    total = len(keys_to_check)
    correct = 0

    for k in keys_to_check:
        if k not in parsed:
            continue
        ref_v = ref.get(k)
        pred_v = parsed.get(k)

        if isinstance(ref_v, bool):
            if isinstance(pred_v, bool) and pred_v == ref_v:
                correct += 1
            elif str(pred_v).lower() in ("true", "yes") and ref_v:
                correct += 1
            elif str(pred_v).lower() in ("false", "no") and not ref_v:
                correct += 1
        elif isinstance(ref_v, (int, float)):
            try:
                ref_f = float(ref_v)
                pred_f = float(pred_v)
                abs_err = abs(pred_f - ref_f)
                abs_tol = v.abs_tolerance or 0.0
                rel_tol = v.rel_tolerance or 0.0
                ok_abs = abs_err <= max(abs_tol, 1e-9)
                ok_rel = (rel_tol > 0 and ref_f != 0 and (abs_err / abs(ref_f)) <= rel_tol)
                if ok_abs or ok_rel:
                    correct += 1
            except (TypeError, ValueError):
                pass
        elif isinstance(ref_v, str):
            if str(pred_v).strip().lower() == ref_v.strip().lower():
                correct += 1
        elif isinstance(ref_v, list):
            if isinstance(pred_v, list):
                # Order-independent set comparison for driver lists
                ref_set = {str(x).strip().lower() for x in ref_v}
                pred_set = {str(x).strip().lower() for x in pred_v}
                if ref_set == pred_set:
                    correct += 1
        else:
            if str(pred_v) == str(ref_v):
                correct += 1

    score = correct / total if total > 0 else 0.0
    if score >= 1.0:
        return True, 1.0, None
    return False, round(score, 3), f"json_field_errors_{total - correct}_of_{total}"
