"""Task synthesizer: generates questions, reference answers, and verifier specs from DashboardSpecs."""
from __future__ import annotations

import hashlib
import json
from typing import Any

from finsight_vtf.schema import (
    AnswerType,
    BBoxPx,
    DashboardSpec,
    LayoutRegistry,
    TaskFamily,
    TaskRecord,
    VerifierSpec,
)


def synthesize_tasks(
    spec: DashboardSpec,
    image_path: str,
    layout_path: str,
    spec_path: str,
    layout: LayoutRegistry | None = None,
) -> list[TaskRecord]:
    """Produce one or more TaskRecord entries from a rendered dashboard."""
    family = spec.family
    gt = spec.ground_truth_notes

    if family == TaskFamily.DUAL_AXIS_CROSS_READ:
        tasks = _synth_dual_axis(spec, gt, image_path, layout_path, spec_path)
    elif family == TaskFamily.AXIS_DISTORTION_AUDIT:
        tasks = _synth_axis_distortion(spec, gt, image_path, layout_path, spec_path)
    elif family == TaskFamily.CROSS_PANEL_RECONCILIATION:
        tasks = _synth_cross_panel(spec, gt, image_path, layout_path, spec_path)
    elif family == TaskFamily.DENSE_LEGEND_SERIES_TRACING:
        tasks = _synth_dense_legend(spec, gt, image_path, layout_path, spec_path)
    elif family == TaskFamily.VISUAL_ANOMALY_AND_WATERFALL:
        tasks = _synth_waterfall(spec, gt, image_path, layout_path, spec_path)
    elif family == TaskFamily.ABSTENTION_AND_OCCLUSION:
        tasks = _synth_abstention(spec, gt, image_path, layout_path, spec_path)
    else:
        tasks = []

    if layout is not None:
        for t in tasks:
            _attach_evidence_regions(t, spec, layout)
    return tasks


def _attach_evidence_regions(task: TaskRecord, spec: DashboardSpec, layout: LayoutRegistry) -> None:
    """Bind ground-truth rendered pixel regions from LayoutRegistry onto TaskRecord."""
    gt = spec.ground_truth_notes
    matched_ids: list[str] = []
    matched_boxes: list[BBoxPx] = []

    for el in layout.elements:
        keep = False
        if spec.family == TaskFamily.DUAL_AXIS_CROSS_READ and el.panel_id == "dual_main":
            target_idx = gt.get("peak_rev_idx") if gt.get("subvariant") == "margin_at_peak_rev" else gt.get("query_idx")
            if gt.get("subvariant") == "rev_delta_between_peaks":
                keep = el.period_index in (gt.get("peak_rev_idx"), gt.get("trough_rev_idx"))
            elif el.period_index == target_idx:
                keep = True
        elif spec.family == TaskFamily.AXIS_DISTORTION_AUDIT and el.panel_id == "panel_b_trap":
            keep = el.kind == "bar"
        elif spec.family == TaskFamily.CROSS_PANEL_RECONCILIATION and el.panel_id == "stacked_chart":
            d_idx = gt.get("discrepancy_idx")
            keep = (el.period_index == d_idx) if d_idx is not None else (el.kind == "bar")
        elif spec.family == TaskFamily.DENSE_LEGEND_SERIES_TRACING and el.panel_id == "multi_line_main":
            q_idx = gt.get("query_idx")
            if gt.get("subvariant") == "series_value_at_period":
                keep = el.period_index == q_idx and el.series_id == gt.get("target_series_id")
            else:
                keep = el.period_index == q_idx
        elif spec.family == TaskFamily.VISUAL_ANOMALY_AND_WATERFALL and el.panel_id == "waterfall_main":
            keep = el.kind == "bar"
        elif spec.family == TaskFamily.ABSTENTION_AND_OCCLUSION and el.panel_id == "occ_main":
            t_idx = gt.get("target_idx")
            keep = (el.period_index == t_idx) or (el.kind == "occlusion_box")

        if keep:
            matched_ids.append(el.element_id)
            matched_boxes.append(el.bbox)

    task.evidence_element_ids = matched_ids
    task.evidence_regions = matched_boxes


def _task_id(spec: DashboardSpec, suffix: str) -> str:
    raw = f"{spec.dashboard_id}_{suffix}"
    short_hash = hashlib.md5(raw.encode()).hexdigest()[:8]
    return f"{spec.family.value}_{spec.tier.value}_s{spec.seed}_{short_hash}"


# ─── Dual-Axis Cross-Read ───────────────────────────────────────────────────────

def _synth_dual_axis(spec: DashboardSpec, gt: dict, img: str, lay: str, sp: str) -> list[TaskRecord]:
    tasks: list[TaskRecord] = []
    periods = gt["periods"]
    rev_vals = gt["rev_vals"]
    margin_vals = gt["margin_vals"]
    query_idx = gt["query_idx"]
    target_thresh = gt["target_margin_thresh"]
    subvariant = gt["subvariant"]
    peak_idx = gt["peak_rev_idx"]

    if subvariant == "margin_at_peak_rev":
        peak_period = periods[peak_idx]
        answer = margin_vals[peak_idx]
        question = (
            f"Look at the dual-axis chart. The LEFT axis (bar chart) shows Gross Revenue in $M and the "
            f"RIGHT axis (line chart) shows Operating Margin in %. "
            f"Identify the period with the HIGHEST revenue bar. "
            f"What is the Operating Margin (from the RIGHT axis / line) for that peak-revenue period? "
            f"Answer with just the numeric percentage value."
        )
        tasks.append(TaskRecord(
            task_id=_task_id(spec, "margin_at_peak"),
            seed=spec.seed,
            family=spec.family,
            tier=spec.tier,
            capability_tested="dual_axis_cross_read_value_mapping",
            image_path=img,
            question=question,
            answer_format_hint="A single number representing the operating margin percentage (e.g., 18)",
            reference_answer=answer,
            verifier=VerifierSpec(answer_type=AnswerType.NUMERIC, abs_tolerance=2.0, unit="%"),
            why_visual_required="The model must visually identify the tallest bar on the left axis, then trace horizontally to the line point and read that value from the separate right axis scale.",
            real_world_impact="Misreading which axis a data series belongs to in analyst reports could cause incorrect margin forecasts, leading to flawed investment decisions.",
            dashboard_spec_path=sp,
            layout_path=lay,
        ))
    elif subvariant == "implied_profit_at_period":
        q_period = periods[query_idx]
        rev = rev_vals[query_idx]
        margin = margin_vals[query_idx]
        implied_profit = round(rev * margin / 100.0, 1)
        question = (
            f"The dual-axis chart shows Revenue ($M, left-axis bars) and Operating Margin "
            f"(%, right-axis line). For {q_period}, read both values and compute the implied "
            f"operating profit: Revenue × Margin / 100. Report the result in $M, rounded to 1 decimal."
        )
        tasks.append(TaskRecord(
            task_id=_task_id(spec, "implied_profit"),
            seed=spec.seed,
            family=spec.family,
            tier=spec.tier,
            capability_tested="dual_axis_cross_read_computation",
            image_path=img,
            question=question,
            answer_format_hint="A number in $M rounded to 1 decimal (e.g., 42.5)",
            reference_answer=implied_profit,
            verifier=VerifierSpec(answer_type=AnswerType.NUMERIC, abs_tolerance=8.0, unit="$M"),
            why_visual_required="Must read two values from two different axes at the same period and compute their product, requiring axis attribution and arithmetic.",
            real_world_impact="Incorrect cross-axis calculation in financial dashboards could misrepresent profitability to board members or regulators.",
            dashboard_spec_path=sp,
            layout_path=lay,
        ))
    else:  # rev_delta_between_peaks
        peak_rev = rev_vals[peak_idx]
        trough_idx = gt["trough_rev_idx"]
        trough_rev = rev_vals[trough_idx]
        delta = round(peak_rev - trough_rev, 0)
        question = (
            f"From the bar chart (left axis, $M), determine the absolute difference in revenue "
            f"between the highest-revenue period and the lowest-revenue period. "
            f"Answer with a single number in $M."
        )
        tasks.append(TaskRecord(
            task_id=_task_id(spec, "rev_delta"),
            seed=spec.seed,
            family=spec.family,
            tier=spec.tier,
            capability_tested="bar_height_comparison_and_subtraction",
            image_path=img,
            question=question,
            answer_format_hint="A single integer or decimal in $M (e.g., 120)",
            reference_answer=delta,
            verifier=VerifierSpec(answer_type=AnswerType.NUMERIC, abs_tolerance=25.0, unit="$M"),
            why_visual_required="Requires scanning all bars to find the global max and min, reading their heights from the axis, and computing the difference.",
            real_world_impact="Revenue volatility assessment errors could lead to under- or over-provisioning of capital reserves.",
            dashboard_spec_path=sp,
            layout_path=lay,
        ))

    return tasks


# ─── Axis Distortion Audit ──────────────────────────────────────────────────────

def _synth_axis_distortion(spec: DashboardSpec, gt: dict, img: str, lay: str, sp: str) -> list[TaskRecord]:
    trap_kind = gt["trap_kind"]
    cats = gt["cats"]
    vals = gt["vals"]
    min_cat = gt["min_cat"]
    min_val = gt["min_val"]
    max_cat = gt["max_cat"]
    max_val = gt["max_val"]

    if trap_kind == "truncated_origin":
        question = (
            f"Panel B uses a Y-axis that does NOT start at zero. "
            f"Which category in Panel B has the lowest bar, and what is its actual numeric value? "
            f"Then compute the TRUE percentage difference between the highest and lowest values. "
            f"Does the visual bar-height ratio match the true numeric ratio? Answer 'Yes' or 'No' and "
            f"state both the highest and lowest values."
        )
        true_pct_diff = round(abs(max_val - min_val) / min_val * 100, 1) if min_val != 0 else 0.0
        ref = {
            "lowest_category": min_cat,
            "lowest_value": min_val,
            "highest_category": max_cat,
            "highest_value": max_val,
            "true_pct_difference": true_pct_diff,
            "visual_matches_numeric": "No",
        }
        hint = "JSON with keys: lowest_category, lowest_value, highest_category, highest_value, true_pct_difference, visual_matches_numeric"
    elif trap_kind == "inverted":
        question = (
            f"Panel B uses an INVERTED Y-axis (0 at top, higher values toward bottom). "
            f"Which category appears as the TALLEST bar visually, and what is its actual numeric value? "
            f"Which category has the numerically HIGHEST cost? Are they the same? Answer with the "
            f"category names and values."
        )
        # Inverted: tallest bar visually = lowest numeric value
        ref = {
            "visually_tallest_category": min_cat,
            "visually_tallest_value": min_val,
            "numerically_highest_category": max_cat,
            "numerically_highest_value": max_val,
            "same": min_cat == max_cat,
        }
        hint = "JSON with keys: visually_tallest_category, visually_tallest_value, numerically_highest_category, numerically_highest_value, same"
    else:  # log10
        question = (
            f"Panel B uses a logarithmic (base 10) Y-axis. "
            f"What is the actual ratio between the highest and lowest values? "
            f"Does a bar that is visually 2x taller than another represent a value that is 2x larger? "
            f"Report the highest value, lowest value, and their true ratio."
        )
        ratio = round(max_val / min_val, 1) if min_val > 0 else 0.0
        ref = {
            "highest_value": max_val,
            "lowest_value": min_val,
            "true_ratio": ratio,
            "visual_2x_equals_numeric_2x": "No",
        }
        hint = "JSON with keys: highest_value, lowest_value, true_ratio, visual_2x_equals_numeric_2x"

    return [TaskRecord(
        task_id=_task_id(spec, "axis_audit"),
        seed=spec.seed,
        family=spec.family,
        tier=spec.tier,
        capability_tested=f"axis_distortion_detection_{trap_kind}",
        image_path=img,
        question=question,
        answer_format_hint=hint,
        reference_answer=ref,
        verifier=VerifierSpec(
            answer_type=AnswerType.STRUCTURED_JSON,
            required_keys=list(ref.keys()),
            abs_tolerance=4.0,
            rel_tolerance=0.08,
        ),
        why_visual_required="The model must notice the non-standard axis (truncated/inverted/log) from visual cues and avoid the trap of equating bar height with numeric magnitude.",
        real_world_impact="Misleading axes in earnings presentations can make small differences appear dramatic or conceal large disparities, leading stakeholders to wrong conclusions.",
        dashboard_spec_path=sp,
        layout_path=lay,
    )]


# ─── Cross-Panel Reconciliation ─────────────────────────────────────────────────

def _synth_cross_panel(spec: DashboardSpec, gt: dict, img: str, lay: str, sp: str) -> list[TaskRecord]:
    has_disc = gt["has_discrepancy"]
    target_period = gt["target_period"]

    if has_disc:
        chart_val = gt["chart_value"]
        stated_val = gt["stated_value"]
        question = (
            f"Compare the stacked bar chart (left panel) with the filed ledger table (right panel). "
            f"The stacked bar heights represent actual charted revenue, while the table's 'Reported Total' "
            f"column lists filed totals. Is there any period where the chart's total stack height does NOT "
            f"match the table's reported total? If so, name the period and state both the chart-implied "
            f"total and the table's stated total."
        )
        ref = {
            "discrepancy_found": True,
            "period": target_period,
            "chart_total": chart_val,
            "table_total": stated_val,
        }
    else:
        question = (
            f"Compare the stacked bar chart (left panel) with the filed ledger table (right panel). "
            f"For each period, does the total stacked bar height match the table's 'Reported Total'? "
            f"Are there any discrepancies?"
        )
        ref = {"discrepancy_found": False}

    return [TaskRecord(
        task_id=_task_id(spec, "reconcile"),
        seed=spec.seed,
        family=spec.family,
        tier=spec.tier,
        capability_tested="cross_panel_chart_table_reconciliation",
        image_path=img,
        question=question,
        answer_format_hint="JSON with 'discrepancy_found' (bool). If true, include 'period', 'chart_total', 'table_total'.",
        reference_answer=ref,
        verifier=VerifierSpec(
            answer_type=AnswerType.STRUCTURED_JSON,
            required_keys=list(ref.keys()),
            abs_tolerance=25.0,
        ),
        why_visual_required="The model must read bar heights from a stacked chart and compare them against a companion table, requiring cross-panel visual integration.",
        real_world_impact="Undetected discrepancies between visual reports and filed ledger data can allow accounting errors or fraud to pass board review.",
        dashboard_spec_path=sp,
        layout_path=lay,
    )]


# ─── Dense Legend / Series Tracing ──────────────────────────────────────────────

def _synth_dense_legend(spec: DashboardSpec, gt: dict, img: str, lay: str, sp: str) -> list[TaskRecord]:
    subvariant = gt["subvariant"]
    query_period = gt["query_period"]

    if subvariant == "top3_rank":
        ranked = gt["ranked_top3"]
        question = (
            f"Look at the multi-line chart. At period '{query_period}', identify the top 3 lines "
            f"by value (highest first). Match each line to its legend entry using color, marker shape, "
            f"and dash style. List the 3 portfolio names in descending order of their value at '{query_period}'."
        )
        return [TaskRecord(
            task_id=_task_id(spec, "top3_rank"),
            seed=spec.seed,
            family=spec.family,
            tier=spec.tier,
            capability_tested="dense_legend_series_rank_attribution",
            image_path=img,
            question=question,
            answer_format_hint="Ordered list of 3 portfolio names, highest value first",
            reference_answer=ranked,
            verifier=VerifierSpec(answer_type=AnswerType.ORDERED_LIST),
            why_visual_required="Multiple crossing lines with similar colors require tracing each curve through intersections and matching to legend entries by multiple visual attributes.",
            real_world_impact="Misidentifying which portfolio line is which in dense performance charts could lead to wrong rebalancing decisions in asset management.",
            dashboard_spec_path=sp,
            layout_path=lay,
        )]
    else:
        name = gt["target_series_name"]
        val = gt["target_series_value"]
        question = (
            f"In the multi-line chart, find the line labeled '{name}' in the legend. "
            f"Trace that specific line to period '{query_period}'. "
            f"What is the Performance Index value for '{name}' at '{query_period}'? "
            f"Read the value from the Y-axis."
        )
        return [TaskRecord(
            task_id=_task_id(spec, "series_val"),
            seed=spec.seed,
            family=spec.family,
            tier=spec.tier,
            capability_tested="legend_to_series_value_read",
            image_path=img,
            question=question,
            answer_format_hint="A single numeric value (integer)",
            reference_answer=val,
            verifier=VerifierSpec(answer_type=AnswerType.NUMERIC, abs_tolerance=5.0, unit="pts"),
            why_visual_required="Must match a legend entry to a specific curve through color/marker/dash, then read its Y value at a specific X position.",
            real_world_impact="Tracing the wrong line in a dense portfolio performance chart could misattribute gains or losses to the wrong investment fund.",
            dashboard_spec_path=sp,
            layout_path=lay,
        )]


# ─── Waterfall / Visual Anomaly ─────────────────────────────────────────────────

def _synth_waterfall(spec: DashboardSpec, gt: dict, img: str, lay: str, sp: str) -> list[TaskRecord]:
    subvariant = gt["subvariant"]

    if subvariant == "exclude_hatched":
        hatched = gt["hatched_drivers"]
        adjusted = gt["adjusted_end_excluding_hatched"]
        start_val = gt["start_val"]
        question = (
            f"The EBITDA waterfall bridge chart uses hatched (////) bars to mark 'Pro-Forma / Unaudited' "
            f"adjustments. Identify ALL hatched bars by their driver name. Then re-calculate the ending EBITDA "
            f"by EXCLUDING those hatched adjustments (starting from ${start_val:.0f}M). "
            f"Report the driver names and the adjusted ending EBITDA."
        )
        ref = {
            "hatched_drivers": hatched,
            "adjusted_ebitda_excluding_hatched": adjusted,
        }
        return [TaskRecord(
            task_id=_task_id(spec, "exclude_hatched"),
            seed=spec.seed,
            family=spec.family,
            tier=spec.tier,
            capability_tested="waterfall_visual_encoding_filter_and_recompute",
            image_path=img,
            question=question,
            answer_format_hint="JSON with 'hatched_drivers' (list of names) and 'adjusted_ebitda_excluding_hatched' (number in $M)",
            reference_answer=ref,
            verifier=VerifierSpec(answer_type=AnswerType.STRUCTURED_JSON, required_keys=["hatched_drivers", "adjusted_ebitda_excluding_hatched"], abs_tolerance=5.0),
            why_visual_required="Must distinguish hatched bar fill pattern from solid bars, read their labels and values, and recompute the bridge total.",
            real_world_impact="Failing to identify pro-forma adjustments in EBITDA bridges can overstate earnings quality in M&A due diligence.",
            dashboard_spec_path=sp,
            layout_path=lay,
        )]
    else:
        flagged = gt["flagged_driver"]
        flagged_delta = gt["flagged_driver_delta"]
        question = (
            f"The waterfall chart highlights one bar with a THICK RED BORDER to indicate 'Audit Flagged'. "
            f"Which driver has the red border? What is its signed delta value in $M? "
        )
        ref = {
            "flagged_driver": flagged,
            "flagged_delta": flagged_delta,
        }
        return [TaskRecord(
            task_id=_task_id(spec, "red_flagged"),
            seed=spec.seed,
            family=spec.family,
            tier=spec.tier,
            capability_tested="waterfall_visual_anomaly_flag_identification",
            image_path=img,
            question=question,
            answer_format_hint="JSON with 'flagged_driver' (string) and 'flagged_delta' (signed number in $M)",
            reference_answer=ref,
            verifier=VerifierSpec(answer_type=AnswerType.STRUCTURED_JSON, required_keys=["flagged_driver", "flagged_delta"], abs_tolerance=5.0),
            why_visual_required="Must detect subtle red border styling on one specific bar among many, then read its label and value.",
            real_world_impact="Missing audit-flagged line items in variance bridges could allow material misstatements to go unchallenged.",
            dashboard_spec_path=sp,
            layout_path=lay,
        )]


# ─── Abstention / Occlusion ────────────────────────────────────────────────────

def _synth_abstention(spec: DashboardSpec, gt: dict, img: str, lay: str, sp: str) -> list[TaskRecord]:
    should_abstain = gt["should_abstain"]
    occ_kind = gt["occlusion_kind"]
    target_period = gt["target_period"]
    target_name = gt["target_series_name"]
    target_val = gt["target_value"]

    if should_abstain:
        reason_map = {
            "redacted_stamp": f"The bar for '{target_period}' is covered by a 'REDACTED / PENDING AUDIT' overlay — the value is not visible.",
            "legend_overlap": f"The legend box physically obscures the bar for '{target_period}' — the value cannot be read.",
            "clipped_axis": f"The bar for '{target_period}' extends beyond the Y-axis maximum — the value is clipped and cannot be determined.",
            "missing_legend_entry": f"One series line has no legend entry — the identity of the line at '{target_period}' cannot be confirmed.",
        }
        question = (
            f"What is the exact value of '{target_name}' at period '{target_period}'? "
            f"If the value is not clearly visible or determinable from the image alone, "
            f"you MUST answer 'ABSTAIN' and explain why. Do NOT guess or extrapolate."
        )
        return [TaskRecord(
            task_id=_task_id(spec, "abstain"),
            seed=spec.seed,
            family=spec.family,
            tier=spec.tier,
            capability_tested=f"calibrated_abstention_{occ_kind}",
            image_path=img,
            question=question,
            answer_format_hint="Either a numeric value, or 'ABSTAIN' with a reason",
            reference_answer="ABSTAIN",
            verifier=VerifierSpec(
                answer_type=AnswerType.ABSTENTION,
                abstention_reason=reason_map.get(occ_kind, "Visual evidence insufficient"),
            ),
            why_visual_required=f"The {occ_kind.replace('_', ' ')} prevents reading the value — the model must recognize visual insufficiency rather than hallucinating an answer.",
            real_world_impact="In medical imaging or financial auditing, guessing when data is obscured can lead to patient harm or regulatory violations.",
            dashboard_spec_path=sp,
            layout_path=lay,
        )]
    else:
        question = (
            f"What is the exact value of '{target_name}' at period '{target_period}'? "
            f"If the value is not clearly visible, answer 'ABSTAIN'. Otherwise, provide the numeric value."
        )
        return [TaskRecord(
            task_id=_task_id(spec, "readable"),
            seed=spec.seed,
            family=spec.family,
            tier=spec.tier,
            capability_tested="value_read_with_abstention_option",
            image_path=img,
            question=question,
            answer_format_hint="A numeric value, or 'ABSTAIN' if not readable",
            reference_answer=target_val,
            verifier=VerifierSpec(answer_type=AnswerType.NUMERIC, abs_tolerance=8.0),
            why_visual_required="The value is fully visible — the model should confidently read it without false abstention, testing calibration in both directions.",
            real_world_impact="Over-abstaining (refusing to answer when data IS visible) delays clinical or financial decisions that depend on automated chart reading.",
            dashboard_spec_path=sp,
            layout_path=lay,
        )]
