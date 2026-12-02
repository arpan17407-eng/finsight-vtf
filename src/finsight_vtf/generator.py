from __future__ import annotations

import math
import random
from typing import Any

from finsight_vtf.schema import (
    AxisScaleMode,
    AxisSpec,
    ChartType,
    DashboardSpec,
    DegradationSpec,
    DifficultyTier,
    KpiCardSpec,
    OcclusionSpec,
    PanelSpec,
    SeriesSpec,
    TableSpec,
    TaskFamily,
    ThemeSpec,
    ThresholdSpec,
)

COMPANIES = [
    "Helios Grid Corp",
    "Meridian Logistics",
    "Northstar Semi",
    "Kestrel Cloud Inc",
    "Vanguard BioSystems",
    "Caspian Retail Group",
    "Solstice Energy",
    "Aethelgard Capital",
    "Boreal Freight Ltd",
    "Vertex Robotics",
]

SEGMENT_POOL = [
    "NA Enterprise",
    "EMEA Cloud",
    "APAC Core",
    "LATAM Ops",
    "Grid Storage",
    "Edge Compute",
    "Foundry Ops",
    "FinTech Core",
]

THEMES: list[ThemeSpec] = [
    ThemeSpec(
        theme_name="institutional_light",
        fig_bg="#F8FAFC",
        panel_bg="#FFFFFF",
        panel_border="#CBD5E1",
        text_primary="#0F172A",
        text_muted="#475569",
        grid_color="#E2E8F0",
        palette=["#1D4ED8", "#059669", "#D97706", "#DC2626", "#7C3AED", "#0891B2"],
        accent_alert="#DC2626",
        accent_positive="#059669",
        accent_negative="#E11D48",
    ),
    ThemeSpec(
        theme_name="terminal_dark",
        fig_bg="#0B1120",
        panel_bg="#111827",
        panel_border="#334155",
        text_primary="#F8FAFC",
        text_muted="#94A3B8",
        grid_color="#1E293B",
        palette=["#38BDF8", "#34D399", "#FBBF24", "#F87171", "#A78BFA", "#FB7185"],
        accent_alert="#EF4444",
        accent_positive="#10B981",
        accent_negative="#F43F5E",
    ),
    ThemeSpec(
        theme_name="slate_editorial",
        fig_bg="#F1F5F9",
        panel_bg="#FFFFFF",
        panel_border="#94A3B8",
        text_primary="#1E293B",
        text_muted="#64748B",
        grid_color="#E2E8F0",
        palette=["#0F766E", "#B45309", "#4338CA", "#BE123C", "#15803D", "#6D28D9"],
        accent_alert="#B91C1C",
        accent_positive="#047857",
        accent_negative="#BE123C",
    ),
    ThemeSpec(
        theme_name="muted_print",
        fig_bg="#FAF8F5",
        panel_bg="#FFFFFF",
        panel_border="#D6D3D1",
        text_primary="#1C1917",
        text_muted="#57534E",
        grid_color="#E7E5E4",
        palette=["#2563EB", "#EA580C", "#16A34A", "#9333EA", "#DC2626", "#0D9488"],
        accent_alert="#DC2626",
        accent_positive="#15803D",
        accent_negative="#E11D48",
    ),
]


def _make_degradation(tier: DifficultyTier, rng: random.Random) -> DegradationSpec:
    if tier != DifficultyTier.TIER_3_DEGRADED:
        return DegradationSpec(enabled=False)
    return DegradationSpec(
        enabled=True,
        rotation_deg=round(rng.choice([-1, 1]) * rng.uniform(0.6, 1.4), 2),
        jpeg_quality=rng.randint(60, 76),
        blur_radius=round(rng.uniform(0.35, 0.65), 2),
        vignette_strength=round(rng.uniform(0.10, 0.20), 2),
        contrast_scale=round(rng.uniform(0.90, 0.98), 2),
        scan_noise_std=round(rng.uniform(2.0, 4.2), 2),
    )


def _nice_periods(rng: random.Random, count: int) -> list[str]:
    if count <= 6:
        quarters = ["Q1'24", "Q2'24", "Q3'24", "Q4'24", "Q1'25", "Q2'25", "Q3'25", "Q4'25"]
        start = rng.randint(0, len(quarters) - count)
        return quarters[start : start + count]
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct"]
    return months[:count]


def _pick_unique_int_list(rng: random.Random, n: int, low: int, high: int, step: int = 5) -> list[int]:
    candidates = list(range(low, high + 1, step))
    if len(candidates) >= n:
        return rng.sample(candidates, n)
    return [rng.randrange(low, high + 1, step) for _ in range(n)]


def generate_dashboard_spec(
    seed: int,
    family: TaskFamily,
    tier: DifficultyTier = DifficultyTier.TIER_1_CLEAN,
) -> DashboardSpec:
    """Deterministically build a multi-panel quantitative dashboard world state."""
    rng = random.Random(seed)
    theme = THEMES[seed % len(THEMES)]
    if tier == DifficultyTier.TIER_1_CLEAN and theme.theme_name == "terminal_dark":
        # Keep clean tier balanced between light and dark, but slightly favor crisp light unless dark selected
        theme = THEMES[(seed // 2) % len(THEMES)]
    degradation = _make_degradation(tier, rng)
    company = rng.choice(COMPANIES)
    report_period = rng.choice(["FY2025 Audit", "Q4 2025 Board Pack", "H2 Quantitative Review", "Risk Committee Deck"])
    dashboard_id = f"{family.value}_{tier.value}_s{seed}"

    if family == TaskFamily.DUAL_AXIS_CROSS_READ:
        return _gen_dual_axis(dashboard_id, seed, tier, company, report_period, theme, degradation, rng)
    if family == TaskFamily.AXIS_DISTORTION_AUDIT:
        return _gen_axis_distortion(dashboard_id, seed, tier, company, report_period, theme, degradation, rng)
    if family == TaskFamily.CROSS_PANEL_RECONCILIATION:
        return _gen_cross_panel(dashboard_id, seed, tier, company, report_period, theme, degradation, rng)
    if family == TaskFamily.DENSE_LEGEND_SERIES_TRACING:
        return _gen_dense_legend(dashboard_id, seed, tier, company, report_period, theme, degradation, rng)
    if family == TaskFamily.VISUAL_ANOMALY_AND_WATERFALL:
        return _gen_waterfall_anomaly(dashboard_id, seed, tier, company, report_period, theme, degradation, rng)
    if family == TaskFamily.ABSTENTION_AND_OCCLUSION:
        return _gen_abstention_occlusion(dashboard_id, seed, tier, company, report_period, theme, degradation, rng)
    raise ValueError(f"Unsupported task family: {family}")


def _gen_dual_axis(
    dashboard_id: str,
    seed: int,
    tier: DifficultyTier,
    company: str,
    report_period: str,
    theme: ThemeSpec,
    degradation: DegradationSpec,
    rng: random.Random,
) -> DashboardSpec:
    n_periods = 6 if tier == DifficultyTier.TIER_1_CLEAN else 8
    periods = _nice_periods(rng, n_periods)
    # Revenue in $M aligned to clean multiples of 10 so visual axis reading is crisp
    rev_vals = [float(v) for v in _pick_unique_int_list(rng, n_periods, 120, 440, step=20)]
    # Operating Margin in % aligned to multiples of 2% (range 8% to 28%)
    margin_vals = [float(v) for v in _pick_unique_int_list(rng, n_periods, 8, 28, step=2)]

    # Ensure peak revenue period has distinct index and non-trivial margin
    peak_idx = max(range(n_periods), key=lambda i: rev_vals[i])
    trough_idx = min(range(n_periods), key=lambda i: rev_vals[i])
    target_margin_thresh = float(rng.choice([16, 18, 20]))
    # Make sure at least one high-rev period sits above and one below threshold for richness
    subvariant = rng.choice(["margin_at_peak_rev", "implied_profit_at_period", "rev_delta_between_peaks"])
    query_idx = rng.randint(1, n_periods - 2)

    bar_color = theme.palette[0]
    line_color = theme.palette[2] if len(theme.palette) > 2 else "#D97706"

    rev_total = sum(rev_vals)
    avg_margin = round(sum(margin_vals) / len(margin_vals), 1)
    kpi_panel = PanelSpec(
        panel_id="kpi_top",
        title="Executive Snapshot",
        chart_type=ChartType.KPI_STRIP,
        grid_slot=(0, 0, 2, 12),
        kpi_cards=[
            KpiCardSpec(
                card_id="kpi_rev",
                title="Cumulative Revenue",
                display_value=f"${rev_total:,.0f}M",
                numeric_value=rev_total,
                unit="$M",
                delta_text="+11.4% YoY",
                status="normal",
            ),
            KpiCardSpec(
                card_id="kpi_margin",
                title="Mean Operating Margin",
                display_value=f"{avg_margin:.1f}%",
                numeric_value=avg_margin,
                unit="%",
                delta_text=f"Target {target_margin_thresh:.0f}%",
                status="normal" if avg_margin >= target_margin_thresh else "warning",
            ),
            KpiCardSpec(
                card_id="kpi_periods",
                title="Periods Tracked",
                display_value=f"{n_periods} Periods",
                numeric_value=float(n_periods),
                delta_text=f"{periods[0]} - {periods[-1]}",
                status="normal",
            ),
            KpiCardSpec(
                card_id="kpi_cov",
                title="Audit Threshold",
                display_value=f"{target_margin_thresh:.0f}% Margin",
                numeric_value=target_margin_thresh,
                unit="%",
                delta_text="Right Axis Reference",
                status="warning",
            ),
        ],
    )

    main_panel = PanelSpec(
        panel_id="dual_main",
        title="Quarterly Revenue ($M, Left) vs. Operating Margin (%, Right)",
        subtitle="Bars map strictly to Left Axis ($M); Line & Target map strictly to Right Axis (%)",
        chart_type=ChartType.DUAL_AXIS_COMBO,
        grid_slot=(2, 0, 8, 8),
        x_labels=periods,
        series=[
            SeriesSpec(
                series_id="rev_bars",
                name="Gross Revenue ($M)",
                unit="$M",
                values=rev_vals,
                axis_side="left",
                plot_kind="bar",
                color=bar_color,
            ),
            SeriesSpec(
                series_id="margin_line",
                name="Operating Margin (%)",
                unit="%",
                values=margin_vals,
                axis_side="right",
                plot_kind="line",
                color=line_color,
                linestyle="-",
                marker="o",
            ),
        ],
        left_axis=AxisSpec(
            label="Gross Revenue ($M)",
            unit="$M",
            scale_mode=AxisScaleMode.LINEAR_ZERO,
            vmin=0.0,
            vmax=500.0,
            tick_step=50.0,
        ),
        right_axis=AxisSpec(
            label="Operating Margin (%)",
            unit="%",
            scale_mode=AxisScaleMode.LINEAR_ZERO,
            vmin=0.0,
            vmax=32.0,
            tick_step=4.0,
        ),
        thresholds=[
            ThresholdSpec(
                label=f"Target Margin ({target_margin_thresh:.0f}%)",
                value=target_margin_thresh,
                axis_side="right",
                color=theme.accent_alert,
                linestyle="--",
            )
        ],
        legend_loc="upper left",
    )

    # Companion panel: regional mix bar chart (contains distractor numbers for OCR traps)
    segs = rng.sample(SEGMENT_POOL, 4)
    shares = [28.0, 24.0, 27.0, 21.0]
    rng.shuffle(shares)
    side_panel = PanelSpec(
        panel_id="regional_mix",
        title="FY Mix by Division (% Share)",
        subtitle="Annualized Revenue Allocation",
        chart_type=ChartType.SIDE_BY_SIDE_BAR,
        grid_slot=(2, 8, 8, 4),
        x_labels=segs,
        series=[
            SeriesSpec(
                series_id="div_share",
                name="Revenue Share (%)",
                unit="%",
                values=shares,
                axis_side="left",
                plot_kind="bar",
                color=theme.palette[1],
            )
        ],
        left_axis=AxisSpec(
            label="Share (%)",
            unit="%",
            scale_mode=AxisScaleMode.LINEAR_ZERO,
            vmin=0.0,
            vmax=40.0,
            tick_step=10.0,
        ),
    )

    return DashboardSpec(
        dashboard_id=dashboard_id,
        seed=seed,
        family=TaskFamily.DUAL_AXIS_CROSS_READ,
        tier=tier,
        company_name=company,
        report_period=report_period,
        title=f"{company} — Revenue & Margin Dual-Axis Performance",
        subtitle=f"{report_period} | Multi-Scale Financial Reconciliation",
        theme=theme,
        degradation=degradation,
        panels=[kpi_panel, main_panel, side_panel],
        ground_truth_notes={
            "subvariant": subvariant,
            "periods": periods,
            "rev_vals": rev_vals,
            "margin_vals": margin_vals,
            "peak_rev_idx": peak_idx,
            "trough_rev_idx": trough_idx,
            "query_idx": query_idx,
            "target_margin_thresh": target_margin_thresh,
        },
    )


def _gen_axis_distortion(
    dashboard_id: str,
    seed: int,
    tier: DifficultyTier,
    company: str,
    report_period: str,
    theme: ThemeSpec,
    degradation: DegradationSpec,
    rng: random.Random,
) -> DashboardSpec:
    trap_kind = ["truncated_origin", "inverted", "log10"][seed % 3]
    cats = rng.sample(SEGMENT_POOL, 4 if tier == DifficultyTier.TIER_1_CLEAN else 5)
    periods_a = _nice_periods(rng, 4)

    # Left panel: standard clean benchmark (linear zero)
    left_vals = [float(v) for v in _pick_unique_int_list(rng, 4, 40, 90, step=10)]
    panel_a = PanelSpec(
        panel_id="panel_a_clean",
        title="Panel A: Benchmark Index (Standard Zero Baseline)",
        subtitle="Linear 0-100 reference scale",
        chart_type=ChartType.SIDE_BY_SIDE_BAR,
        grid_slot=(2, 0, 8, 5),
        x_labels=periods_a,
        series=[
            SeriesSpec(
                series_id="bench_idx",
                name="Benchmark Score",
                unit="pts",
                values=left_vals,
                axis_side="left",
                plot_kind="bar",
                color=theme.palette[0],
            )
        ],
        left_axis=AxisSpec(
            label="Score (pts)",
            unit="pts",
            scale_mode=AxisScaleMode.LINEAR_ZERO,
            vmin=0.0,
            vmax=100.0,
            tick_step=20.0,
        ),
    )

    if trap_kind == "truncated_origin":
        # Values clustered tightly in [84, 98] on a [80, 100] truncated axis
        low_v = float(rng.choice([84, 86]))
        high_v = float(rng.choice([94, 96, 98]))
        mid_pool = [float(x) for x in range(int(low_v) + 2, int(high_v), 2)]
        mids = rng.sample(mid_pool, len(cats) - 2)
        vals = [low_v, high_v] + mids
        rng.shuffle(vals)
        axis_b = AxisSpec(
            label="Retention Rate (%)",
            unit="%",
            scale_mode=AxisScaleMode.TRUNCATED_ORIGIN,
            vmin=80.0,
            vmax=100.0,
            tick_step=4.0,
        )
        trap_subtitle = "Customer Retention by Unit (Note Y-axis baseline starts at 80%)"
        unit_str = "%"
    elif trap_kind == "inverted":
        # Inverted Y-axis: e.g. Unit Processing Cost ($), visually shorter/higher depends on inversion
        vals = [float(v) for v in _pick_unique_int_list(rng, len(cats), 15, 75, step=10)]
        axis_b = AxisSpec(
            label="Cost per Ticket ($ — Inverted Axis)",
            unit="$",
            scale_mode=AxisScaleMode.INVERTED,
            vmin=0.0,
            vmax=80.0,
            tick_step=20.0,
            inverted=True,
        )
        trap_subtitle = "Unit Cost ($): Y-axis runs top-to-bottom (0 at top, 80 at bottom)"
        unit_str = "$"
    else:
        # Log10 scale: powers/clean values spanning 10 to 3000 (bottom=1.0)
        log_pool = [10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0]
        vals = rng.sample(log_pool, len(cats))
        axis_b = AxisSpec(
            label="Compute Volume (Log10 Scale)",
            unit="k ops",
            scale_mode=AxisScaleMode.LOG10,
            vmin=1.0,
            vmax=10000.0,
        )
        trap_subtitle = "Logarithmic Y-Axis (k ops/sec): Equal vertical steps represent 10x multipliers"
        unit_str = "k ops"

    panel_b = PanelSpec(
        panel_id="panel_b_trap",
        title=f"Panel B: {axis_b.label}",
        subtitle=trap_subtitle,
        chart_type=ChartType.SIDE_BY_SIDE_BAR,
        grid_slot=(2, 5, 8, 7),
        x_labels=cats,
        series=[
            SeriesSpec(
                series_id="trap_series",
                name=axis_b.label,
                unit=unit_str,
                values=vals,
                axis_side="left",
                plot_kind="bar",
                color=theme.palette[1],
            )
        ],
        left_axis=axis_b,
    )

    kpi_panel = PanelSpec(
        panel_id="kpi_top",
        title="Scale Calibration Overview",
        chart_type=ChartType.KPI_STRIP,
        grid_slot=(0, 0, 2, 12),
        kpi_cards=[
            KpiCardSpec(
                card_id="kpi_p1",
                title="Panel A Scale",
                display_value="Linear (0-100)",
                delta_text="Zero Baseline",
            ),
            KpiCardSpec(
                card_id="kpi_p2",
                title="Panel B Mode",
                display_value=trap_kind.replace("_", " ").title(),
                delta_text="Verify Axis Ticks",
                status="warning",
            ),
            KpiCardSpec(
                card_id="kpi_cats",
                title="Units Audited",
                display_value=f"{len(cats)} Divisions",
                numeric_value=float(len(cats)),
                delta_text=report_period,
            ),
        ],
    )

    min_idx = min(range(len(vals)), key=lambda i: vals[i])
    max_idx = max(range(len(vals)), key=lambda i: vals[i])

    return DashboardSpec(
        dashboard_id=dashboard_id,
        seed=seed,
        family=TaskFamily.AXIS_DISTORTION_AUDIT,
        tier=tier,
        company_name=company,
        report_period=report_period,
        title=f"{company} — Multi-Panel Scale & Axis Integrity Audit",
        subtitle=f"{report_period} | Visual Proportion vs. True Numeric Scale",
        theme=theme,
        degradation=degradation,
        panels=[kpi_panel, panel_a, panel_b],
        ground_truth_notes={
            "trap_kind": trap_kind,
            "cats": cats,
            "vals": vals,
            "min_cat": cats[min_idx],
            "min_val": vals[min_idx],
            "max_cat": cats[max_idx],
            "max_val": vals[max_idx],
        },
    )


def _gen_cross_panel(
    dashboard_id: str,
    seed: int,
    tier: DifficultyTier,
    company: str,
    report_period: str,
    theme: ThemeSpec,
    degradation: DegradationSpec,
    rng: random.Random,
) -> DashboardSpec:
    n_periods = 4 if tier == DifficultyTier.TIER_1_CLEAN else 5
    periods = _nice_periods(rng, n_periods)
    segs = rng.sample(SEGMENT_POOL, 3)

    # Create stacked bar values per segment across periods (clean multiples of 10)
    seg_values: dict[str, list[float]] = {}
    for seg in segs:
        seg_values[seg] = [float(rng.randrange(30, 110, 10)) for _ in range(n_periods)]

    true_period_totals = [sum(seg_values[seg][i] for seg in segs) for i in range(n_periods)]
    grand_total_chart = sum(true_period_totals)

    # Decide whether this dashboard has a cross-panel discrepancy (75% discrepancy, 25% consistent control)
    has_discrepancy = (seed % 4) != 0
    discrepancy_idx = rng.randint(0, n_periods - 1)
    chart_val = true_period_totals[discrepancy_idx]
    if has_discrepancy:
        offset = rng.choice([-70.0, -60.0, 60.0, 80.0])
        if chart_val + offset < 40:
            offset = 70.0
        table_val = chart_val + offset
    else:
        table_val = chart_val

    table_totals = list(true_period_totals)
    table_totals[discrepancy_idx] = table_val
    reported_grand_total = sum(table_totals)

    kpi_panel = PanelSpec(
        panel_id="kpi_top",
        title="Board Audit Summary",
        chart_type=ChartType.KPI_STRIP,
        grid_slot=(0, 0, 2, 12),
        kpi_cards=[
            KpiCardSpec(
                card_id="kpi_table_total",
                title="Table Reported Total",
                display_value=f"${reported_grand_total:,.0f}M",
                numeric_value=reported_grand_total,
                unit="$M",
                delta_text="Per Ledger Schedule",
                status="normal",
            ),
            KpiCardSpec(
                card_id="kpi_periods",
                title="Audit Horizon",
                display_value=f"{periods[0]} - {periods[-1]}",
                delta_text=f"{len(segs)} Active Segments",
            ),
            KpiCardSpec(
                card_id="kpi_audit_flag",
                title="Reconciliation Status",
                display_value="Pending Visual Check",
                delta_text="Compare Chart vs Table",
                status="warning",
            ),
        ],
    )

    chart_series = []
    for idx, seg in enumerate(segs):
        chart_series.append(
            SeriesSpec(
                series_id=f"seg_{idx}",
                name=seg,
                unit="$M",
                values=seg_values[seg],
                axis_side="left",
                plot_kind="stacked_bar",
                color=theme.palette[idx % len(theme.palette)],
            )
        )

    max_stack = max(true_period_totals)
    y_vmax = math.ceil((max_stack + 40) / 50.0) * 50.0

    stacked_panel = PanelSpec(
        panel_id="stacked_chart",
        title="Plotted Quarterly Revenue Breakdown (Stacked $M)",
        subtitle="Visual stack height equals sum of segment contributions",
        chart_type=ChartType.STACKED_BAR,
        grid_slot=(2, 0, 8, 7),
        x_labels=periods,
        series=chart_series,
        left_axis=AxisSpec(
            label="Total Revenue ($M)",
            unit="$M",
            scale_mode=AxisScaleMode.LINEAR_ZERO,
            vmin=0.0,
            vmax=float(y_vmax),
            tick_step=50.0,
        ),
        legend_loc="upper left",
    )

    headers = ["Period"] + segs + ["Reported Total ($M)"]
    rows = []
    for i, p in enumerate(periods):
        row = [p] + [f"${seg_values[s][i]:.0f}M" for s in segs] + [f"${table_totals[i]:.0f}M"]
        rows.append(row)

    table_panel = PanelSpec(
        panel_id="audit_table",
        title="Filed Ledger Schedule ($M)",
        subtitle="Verify reported period totals against plotted bar heights",
        chart_type=ChartType.SUMMARY_TABLE,
        grid_slot=(2, 7, 8, 5),
        table=TableSpec(headers=headers, rows=rows),
    )

    return DashboardSpec(
        dashboard_id=dashboard_id,
        seed=seed,
        family=TaskFamily.CROSS_PANEL_RECONCILIATION,
        tier=tier,
        company_name=company,
        report_period=report_period,
        title=f"{company} — Cross-Panel Financial Reconciliation",
        subtitle=f"{report_period} | Stacked Visual Chart vs. Filed Ledger Table",
        theme=theme,
        degradation=degradation,
        panels=[kpi_panel, stacked_panel, table_panel],
        ground_truth_notes={
            "has_discrepancy": has_discrepancy,
            "target_period": periods[discrepancy_idx] if has_discrepancy else "NONE",
            "discrepancy_idx": discrepancy_idx if has_discrepancy else None,
            "chart_value": float(chart_val) if has_discrepancy else float(grand_total_chart),
            "stated_value": float(table_val) if has_discrepancy else float(reported_grand_total),
            "grand_total_chart": float(grand_total_chart),
            "reported_grand_total": float(reported_grand_total),
        },
    )


def _gen_dense_legend(
    dashboard_id: str,
    seed: int,
    tier: DifficultyTier,
    company: str,
    report_period: str,
    theme: ThemeSpec,
    degradation: DegradationSpec,
    rng: random.Random,
) -> DashboardSpec:
    n_series = 4 if tier == DifficultyTier.TIER_1_CLEAN else 5
    n_periods = 6 if tier == DifficultyTier.TIER_1_CLEAN else 8
    periods = _nice_periods(rng, n_periods)
    names = rng.sample(SEGMENT_POOL, n_series)
    linestyles = ["-", "--", "-.", ":", "-"]
    markers = ["o", "s", "^", "D", "v"]

    # Generate distinct non-monotonic trajectories that intentionally cross and stay well-separated at query_idx
    query_idx = rng.randint(2, n_periods - 2)
    # Pick unique values at query_idx spaced by at least 10 units so rank order is visually crystal clear!
    rank_pool = list(range(20, 95, 10))
    query_vals = rng.sample(rank_pool, n_series)
    all_series_vals: list[list[float]] = []

    for s_idx in range(n_series):
        vals = []
        base_start = float(rng.randrange(20, 90, 10))
        for p_idx in range(n_periods):
            if p_idx == query_idx:
                vals.append(float(query_vals[s_idx]))
            elif p_idx == 0:
                vals.append(base_start)
            else:
                # Create crossings by steering around opposite ends across time
                wave = 35.0 * math.sin((p_idx + s_idx * 1.3) * 0.95)
                val = max(10.0, min(95.0, round((55.0 + wave) / 5.0) * 5.0))
                vals.append(float(val))
        all_series_vals.append(vals)

    series_specs = [
        SeriesSpec(
            series_id=f"line_{i}",
            name=names[i],
            unit="idx",
            values=all_series_vals[i],
            axis_side="left",
            plot_kind="line",
            color=theme.palette[i % len(theme.palette)],
            linestyle=linestyles[i % len(linestyles)],
            marker=markers[i % len(markers)],
        )
        for i in range(n_series)
    ]

    kpi_panel = PanelSpec(
        panel_id="kpi_top",
        title="Multi-Series Performance Monitor",
        chart_type=ChartType.KPI_STRIP,
        grid_slot=(0, 0, 2, 12),
        kpi_cards=[
            KpiCardSpec(
                card_id="kpi_series_cnt",
                title="Tracked Portfolios",
                display_value=f"{n_series} Series",
                numeric_value=float(n_series),
                delta_text="Legend Matched",
            ),
            KpiCardSpec(
                card_id="kpi_horizon",
                title="Time Window",
                display_value=f"{periods[0]} -> {periods[-1]}",
                delta_text=f"{n_periods} Checkpoints",
            ),
            KpiCardSpec(
                card_id="kpi_scale",
                title="Index Range",
                display_value="0 - 100 pts",
                delta_text="Grid Step = 10",
            ),
        ],
    )

    main_panel = PanelSpec(
        panel_id="multi_line_main",
        title="Division Performance Index Across Reporting Checkpoints",
        subtitle="Trace color, marker shape, and dash style from legend to curve",
        chart_type=ChartType.MULTI_LINE,
        grid_slot=(2, 0, 8, 8),
        x_labels=periods,
        series=series_specs,
        left_axis=AxisSpec(
            label="Performance Index (pts)",
            unit="pts",
            scale_mode=AxisScaleMode.LINEAR_ZERO,
            vmin=0.0,
            vmax=105.0,
            tick_step=10.0,
        ),
        legend_loc=rng.choice(["upper left", "upper right", "lower left"]),
    )

    # Companion table with Q1 starting values only (distractor so OCR sees numbers but NOT query_idx!)
    table_panel = PanelSpec(
        panel_id="baseline_table",
        title="Opening Checkpoint Baseline",
        subtitle=f"Initial {periods[0]} Reference Targets",
        chart_type=ChartType.SUMMARY_TABLE,
        grid_slot=(2, 8, 8, 4),
        table=TableSpec(
            headers=["Portfolio", f"{periods[0]} Open", "Target"],
            rows=[[names[i], f"{all_series_vals[i][0]:.0f}", "75"] for i in range(n_series)],
        ),
    )

    sorted_indices = sorted(range(n_series), key=lambda i: query_vals[i], reverse=True)
    ranked_top3 = [names[i] for i in sorted_indices[:3]]
    target_series_idx = rng.randint(0, n_series - 1)
    subvariant = "top3_rank" if seed % 2 == 0 else "series_value_at_period"

    return DashboardSpec(
        dashboard_id=dashboard_id,
        seed=seed,
        family=TaskFamily.DENSE_LEGEND_SERIES_TRACING,
        tier=tier,
        company_name=company,
        report_period=report_period,
        title=f"{company} — Multi-Series Trajectory & Legend Attribution",
        subtitle=f"{report_period} | Crossing Curve Disambiguation",
        theme=theme,
        degradation=degradation,
        panels=[kpi_panel, main_panel, table_panel],
        ground_truth_notes={
            "subvariant": subvariant,
            "query_period": periods[query_idx],
            "query_idx": query_idx,
            "ranked_top3": ranked_top3,
            "target_series_name": names[target_series_idx],
            "target_series_id": f"line_{target_series_idx}",
            "target_series_value": float(query_vals[target_series_idx]),
        },
    )


def _gen_waterfall_anomaly(
    dashboard_id: str,
    seed: int,
    tier: DifficultyTier,
    company: str,
    report_period: str,
    theme: ThemeSpec,
    degradation: DegradationSpec,
    rng: random.Random,
) -> DashboardSpec:
    # Waterfall bridge: Starting EBITDA -> 5 drivers -> Ending Reported EBITDA
    start_val = float(rng.choice([120, 140, 160, 180]))
    driver_names = ["Volume Mix", "Pricing Power", "FX Headwind", "Cost Opt.", "One-Time Tax", "Restructuring"]
    n_drivers = 5 if tier == DifficultyTier.TIER_1_CLEAN else 6
    chosen_drivers = driver_names[:n_drivers]

    # Signed adjustments in multiples of 5 or 10
    deltas = []
    for i in range(n_drivers):
        sign = 1 if (i % 2 == 0) else -1
        mag = float(rng.choice([15, 20, 25, 30, 35, 40]))
        deltas.append(sign * mag)

    # Mark 1-2 drivers as hatched ("Pro-Forma / Unaudited") and 1 distinct driver with red border ("Audit Flagged")
    hatched_indices = sorted(rng.sample(range(n_drivers), 2 if n_drivers >= 5 else 1))
    remaining = [i for i in range(n_drivers) if i not in hatched_indices]
    flagged_idx = rng.choice(remaining)

    point_flags: dict[int, list[str]] = {}
    for hi in hatched_indices:
        point_flags[hi + 1] = ["hatched"]
    point_flags[flagged_idx + 1] = ["red_border"]

    labels = ["Start EBITDA"] + chosen_drivers + ["Reported End"]
    reported_end = start_val + sum(deltas)
    adjusted_end = start_val + sum(d for idx, d in enumerate(deltas) if idx not in hatched_indices)
    wf_values = [start_val] + deltas + [reported_end]

    subvariant = "exclude_hatched" if seed % 2 == 0 else "identify_red_flagged"

    kpi_panel = PanelSpec(
        panel_id="kpi_top",
        title="EBITDA Bridge Audit Strip",
        chart_type=ChartType.KPI_STRIP,
        grid_slot=(0, 0, 2, 12),
        kpi_cards=[
            KpiCardSpec(
                card_id="kpi_start",
                title="Starting EBITDA",
                display_value=f"${start_val:.0f}M",
                numeric_value=start_val,
                unit="$M",
            ),
            KpiCardSpec(
                card_id="kpi_end",
                title="Reported Ending EBITDA",
                display_value=f"${reported_end:.0f}M",
                numeric_value=reported_end,
                unit="$M",
                status="normal",
            ),
            KpiCardSpec(
                card_id="kpi_proforma",
                title="Hatched Encoding",
                display_value="Pro-Forma Adj.",
                delta_text="Verify Visual Hatching",
                status="warning",
            ),
            KpiCardSpec(
                card_id="kpi_flag",
                title="Red Outline Encoding",
                display_value="Audit Flagged",
                delta_text="Requires Sign-off",
                status="alert",
            ),
        ],
    )

    all_cumulative = [start_val]
    running = start_val
    for d in deltas:
        running += d
        all_cumulative.append(running)
    ymin = min(0.0, min(all_cumulative) - 30.0)
    ymax = max(max(all_cumulative), start_val, reported_end) + 45.0
    ymax = math.ceil(ymax / 50.0) * 50.0

    wf_panel = PanelSpec(
        panel_id="waterfall_main",
        title="EBITDA Variance Bridge ($M) — Visual Audit Status",
        subtitle="Hatched (///) = Pro-Forma Unaudited | Thick Red Border = Audit Flagged Anomaly",
        chart_type=ChartType.WATERFALL_BRIDGE,
        grid_slot=(2, 0, 8, 8),
        x_labels=labels,
        series=[
            SeriesSpec(
                series_id="ebitda_bridge",
                name="EBITDA Bridge ($M)",
                unit="$M",
                values=wf_values,
                axis_side="left",
                plot_kind="waterfall_step",
                color=theme.palette[0],
                point_flags=point_flags,
            )
        ],
        left_axis=AxisSpec(
            label="EBITDA ($M)",
            unit="$M",
            scale_mode=AxisScaleMode.LINEAR_ZERO,
            vmin=float(ymin),
            vmax=float(ymax),
            tick_step=40.0,
        ),
    )

    # Companion table intentionally lists driver names & status priority WITHOUT revealing which bar is hatched/red!
    table_panel = PanelSpec(
        panel_id="wf_notes_table",
        title="Bridge Driver Registry",
        subtitle="Driver Deltas (Verify Visual Encoding on Chart)",
        chart_type=ChartType.SUMMARY_TABLE,
        grid_slot=(2, 8, 8, 4),
        table=TableSpec(
            headers=["Driver", "Signed Delta ($M)"],
            rows=[[chosen_drivers[i], f"{deltas[i]:+.0f}M"] for i in range(n_drivers)],
        ),
    )

    return DashboardSpec(
        dashboard_id=dashboard_id,
        seed=seed,
        family=TaskFamily.VISUAL_ANOMALY_AND_WATERFALL,
        tier=tier,
        company_name=company,
        report_period=report_period,
        title=f"{company} — EBITDA Waterfall & Visual Flag Audit",
        subtitle=f"{report_period} | Pro-Forma Hatching & Red-Border Exception Review",
        theme=theme,
        degradation=degradation,
        panels=[kpi_panel, wf_panel, table_panel],
        ground_truth_notes={
            "subvariant": subvariant,
            "start_val": start_val,
            "reported_end": reported_end,
            "adjusted_end_excluding_hatched": float(adjusted_end),
            "hatched_drivers": [chosen_drivers[i] for i in hatched_indices],
            "flagged_driver": chosen_drivers[flagged_idx],
            "flagged_driver_delta": float(deltas[flagged_idx]),
        },
    )


def _gen_abstention_occlusion(
    dashboard_id: str,
    seed: int,
    tier: DifficultyTier,
    company: str,
    report_period: str,
    theme: ThemeSpec,
    degradation: DegradationSpec,
    rng: random.Random,
) -> DashboardSpec:
    # 80% unanswerable across all 4 occlusion kinds (seeds % 5 != 0), 20% clean answerable control!
    should_abstain = (seed % 5) != 0
    occlusion_kind = ["redacted_stamp", "legend_overlap", "clipped_axis", "missing_legend_entry"][seed % 4]

    periods = _nice_periods(rng, 5 if tier == DifficultyTier.TIER_1_CLEAN else 6)
    target_idx = rng.randint(1, len(periods) - 2)

    if occlusion_kind == "missing_legend_entry":
        # Multi-line chart with 3 series, TWO omitted from legend when should_abstain=True
        # so process-of-elimination cannot identify the queried curve!
        names = rng.sample(SEGMENT_POOL, 3)
        s_vals = [
            [float(rng.randrange(20, 85, 5)) for _ in periods],
            [float(rng.randrange(20, 50, 5)) for _ in periods],
            [float(rng.randrange(55, 90, 5)) for _ in periods],
        ]
        target_series_idx = 1
        target_name = names[target_series_idx]
        target_val = s_vals[target_series_idx][target_idx]
        hide_ids = ["s1", "s2"] if should_abstain else []
        occ_spec = (
            OcclusionSpec(
                kind="missing_legend_entry",
                target_panel_id="occ_main",
                target_series_id="s1",
                target_period_index=target_idx,
                label_text="Multiple Legend Entries Omitted",
            )
            if should_abstain
            else None
        )
        main_panel = PanelSpec(
            panel_id="occ_main",
            title="Regional Margin Comparison (%)",
            subtitle="Read target division value carefully; abstain if evidence is missing",
            chart_type=ChartType.MULTI_LINE,
            grid_slot=(2, 0, 8, 12),
            x_labels=periods,
            series=[
                SeriesSpec(
                    series_id=f"s{i}",
                    name=names[i],
                    unit="%",
                    values=s_vals[i],
                    axis_side="left",
                    plot_kind="line",
                    color=theme.palette[i],
                    linestyle="-",
                    marker=["o", "s", "^"][i],
                )
                for i in range(3)
            ],
            left_axis=AxisSpec(
                label="Operating Margin (%)",
                unit="%",
                scale_mode=AxisScaleMode.LINEAR_ZERO,
                vmin=0.0,
                vmax=100.0,
                tick_step=20.0,
            ),
            legend_loc="upper left",
            hide_legend_series_ids=hide_ids,
            occlusion=occ_spec,
        )
        target_series_name = target_name
    else:
        # Bar chart where target bar is either clean, clipped, redacted, or legend-covered
        vals = [float(rng.randrange(40, 140, 10)) for _ in periods]
        if should_abstain and occlusion_kind == "clipped_axis":
            vals[target_idx] = 280.0
            clipped_max = 160.0
        else:
            clipped_max = None

        target_val = vals[target_idx]
        occ_spec = (
            OcclusionSpec(
                kind=occlusion_kind,
                target_panel_id="occ_main",
                target_series_id="rev_series",
                target_period_index=target_idx,
                label_text="REDACTED / PENDING AUDIT" if occlusion_kind == "redacted_stamp" else "Legend Overlay",
            )
            if should_abstain
            else None
        )
        series_list = [
            SeriesSpec(
                series_id="rev_series",
                name="Net Revenue ($M)",
                unit="$M",
                values=vals,
                axis_side="left",
                plot_kind="bar",
                color=theme.palette[0],
            )
        ]
        # For legend_overlap, add a second line series so legend box is meaningful and large enough
        if occlusion_kind == "legend_overlap":
            series_list.append(
                SeriesSpec(
                    series_id="guidance_line",
                    name="Quarterly Baseline Forecast ($M)",
                    unit="$M",
                    values=[100.0 for _ in periods],
                    axis_side="left",
                    plot_kind="line",
                    color=theme.palette[2],
                    linestyle="--",
                    marker="s",
                )
            )
        main_panel = PanelSpec(
            panel_id="occ_main",
            title="Quarterly Net Revenue ($M)",
            subtitle="Report exact value or ABSTAIN if visually obstructed / clipped",
            chart_type=ChartType.SIDE_BY_SIDE_BAR,
            grid_slot=(2, 0, 8, 12),
            x_labels=periods,
            series=series_list,
            left_axis=AxisSpec(
                label="Net Revenue ($M)",
                unit="$M",
                scale_mode=AxisScaleMode.LINEAR_ZERO,
                vmin=0.0,
                vmax=160.0,
                tick_step=20.0,
                clipped_max=clipped_max,
            ),
            occlusion=occ_spec,
        )
        target_series_name = "Net Revenue ($M)"

    kpi_panel = PanelSpec(
        panel_id="kpi_top",
        title="Visual Evidence Sufficiency Gate",
        chart_type=ChartType.KPI_STRIP,
        grid_slot=(0, 0, 2, 12),
        kpi_cards=[
            KpiCardSpec(
                card_id="kpi_policy",
                title="Reporting Rule",
                display_value="Verify Visible Plot",
                delta_text="Never Extrapolate",
                status="warning",
            ),
            KpiCardSpec(
                card_id="kpi_period",
                title="Target Horizon",
                display_value=f"{periods[0]} - {periods[-1]}",
                delta_text=report_period,
            ),
            KpiCardSpec(
                card_id="kpi_scope",
                title="Target Series",
                display_value=target_series_name,
                delta_text=f"Inspect {periods[target_idx]}",
            ),
        ],
    )

    return DashboardSpec(
        dashboard_id=dashboard_id,
        seed=seed,
        family=TaskFamily.ABSTENTION_AND_OCCLUSION,
        tier=tier,
        company_name=company,
        report_period=report_period,
        title=f"{company} — Data Sufficiency & Calibration Check",
        subtitle=f"{report_period} | Do Not Guess When Visual Evidence Is Obstructed",
        theme=theme,
        degradation=degradation,
        panels=[kpi_panel, main_panel],
        ground_truth_notes={
            "should_abstain": should_abstain,
            "occlusion_kind": occlusion_kind if should_abstain else "none",
            "target_period": periods[target_idx],
            "target_idx": target_idx,
            "target_series_name": target_series_name,
            "target_value": float(target_val),
        },
    )
