"""Matplotlib renderer: turns a DashboardSpec into a PNG image + exact pixel LayoutRegistry."""
from __future__ import annotations

import io
import math
import os
import tempfile
from pathlib import Path
from typing import Any

# Ensure writable Matplotlib cache directory in sandboxed / containerized environments
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "finsight_mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.figure import Figure
from PIL import Image, ImageEnhance, ImageFilter

from finsight_vtf.schema import (
    AxisScaleMode,
    BBoxPx,
    ChartType,
    DashboardSpec,
    LayoutRegistry,
    PanelSpec,
    RenderedElement,
)


def render_dashboard(spec: DashboardSpec, out_dir: Path) -> tuple[Path, LayoutRegistry]:
    """Render the dashboard to an exact-dimension PNG and return (image_path, layout_registry)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / f"{spec.dashboard_id}.png"

    fig, tracked_artists = _build_figure(spec)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas_w, canvas_h = fig.canvas.get_width_height()

    registry = _extract_layout_registry(spec, tracked_artists, renderer, canvas_w, canvas_h)

    fig.savefig(str(raw_path), dpi=spec.dpi, facecolor=fig.get_facecolor())
    plt.close(fig)

    if spec.degradation.enabled:
        raw_path = _apply_degradation(raw_path, spec)

    return raw_path, registry


def _build_figure(spec: DashboardSpec) -> tuple[Figure, dict[str, Any]]:
    w_in = spec.width_px / spec.dpi
    h_in = spec.height_px / spec.dpi
    fig = plt.figure(figsize=(w_in, h_in), dpi=spec.dpi, facecolor=spec.theme.fig_bg)
    fig.subplots_adjust(left=0.06, right=0.95, top=0.88, bottom=0.08, hspace=1.25, wspace=1.05)

    gs = fig.add_gridspec(spec.grid_rows, spec.grid_cols)

    tracked: dict[str, Any] = {
        "bars": [],
        "points": [],
        "kpi_cards": [],
        "table_cells": [],
        "occlusion_boxes": [],
        "legends": [],
        "ocr_texts": [],
    }

    title_obj = fig.suptitle(
        spec.title,
        fontsize=14,
        fontweight="bold",
        color=spec.theme.text_primary,
        y=0.965,
        x=0.5,
        ha="center",
    )
    sub_obj = fig.text(
        0.5,
        0.925,
        spec.subtitle,
        fontsize=9.5,
        color=spec.theme.text_muted,
        ha="center",
    )
    tracked["ocr_texts"].extend([
        ("title", spec.title, title_obj),
        ("subtitle", spec.subtitle, sub_obj),
    ])

    for panel in spec.panels:
        r0, c0, rs, cs = panel.grid_slot
        slot = gs[r0 : r0 + rs, c0 : c0 + cs]
        if panel.chart_type == ChartType.KPI_STRIP:
            _draw_kpi_strip(fig, slot, panel, spec, tracked)
        elif panel.chart_type == ChartType.SUMMARY_TABLE:
            ax = fig.add_subplot(slot)
            _draw_summary_table(ax, panel, spec, tracked)
        elif panel.chart_type == ChartType.WATERFALL_BRIDGE:
            ax = fig.add_subplot(slot)
            _draw_waterfall(ax, panel, spec, tracked)
        elif panel.chart_type == ChartType.STACKED_BAR:
            ax = fig.add_subplot(slot)
            _draw_stacked_bar(ax, panel, spec, tracked)
        elif panel.chart_type == ChartType.MULTI_LINE:
            ax = fig.add_subplot(slot)
            _draw_multi_line(ax, panel, spec, tracked)
        elif panel.chart_type == ChartType.DUAL_AXIS_COMBO:
            ax = fig.add_subplot(slot)
            _draw_dual_axis_combo(ax, panel, spec, tracked)
        elif panel.chart_type == ChartType.SIDE_BY_SIDE_BAR:
            ax = fig.add_subplot(slot)
            if panel.panel_id == "regional_mix":
                pos = ax.get_position()
                ax.set_position([pos.x0 + 0.032, pos.y0, max(0.12, pos.width - 0.032), pos.height])
            _draw_side_by_side_bar(ax, panel, spec, tracked)
        else:
            ax = fig.add_subplot(slot)
            ax.set_facecolor(spec.theme.panel_bg)
            t = ax.text(0.5, 0.5, f"[{panel.chart_type.value}]", transform=ax.transAxes, ha="center")
            tracked["ocr_texts"].append((panel.panel_id, panel.chart_type.value, t))

    return fig, tracked


# ── KPI strip ──────────────────────────────────────────────────────────────────

def _draw_kpi_strip(
    fig: Figure,
    gs_slot: Any,
    panel: PanelSpec,
    spec: DashboardSpec,
    tracked: dict[str, Any],
) -> None:
    n = len(panel.kpi_cards)
    if n == 0:
        return
    inner = gs_slot.subgridspec(1, n, wspace=0.14)
    for i, card in enumerate(panel.kpi_cards):
        ax = fig.add_subplot(inner[0, i])
        pos = ax.get_position()
        ax.set_position([pos.x0, pos.y0 + 0.032, pos.width, pos.height * 0.96])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_facecolor(spec.theme.panel_bg)
        for spine in ax.spines.values():
            spine.set_color(spec.theme.panel_border)
            spine.set_linewidth(0.9)
        ax.set_xticks([])
        ax.set_yticks([])

        status_colors = {
            "normal": spec.theme.text_primary,
            "warning": spec.theme.accent_alert,
            "alert": spec.theme.accent_negative,
        }
        val_color = status_colors.get(card.status, spec.theme.text_primary)

        t1 = ax.text(0.5, 0.77, card.title, fontsize=8, color=spec.theme.text_muted,
                     ha="center", va="center", transform=ax.transAxes)
        t2 = ax.text(0.5, 0.46, card.display_value, fontsize=13.5, color=val_color,
                     ha="center", va="center", fontweight="bold", transform=ax.transAxes)
        tracked["kpi_cards"].append((panel.panel_id, card.card_id, f"{card.title}: {card.display_value}", ax))
        tracked["ocr_texts"].extend([
            (panel.panel_id, card.title, t1),
            (panel.panel_id, card.display_value, t2),
        ])
        if card.delta_text:
            t3 = ax.text(0.5, 0.17, card.delta_text, fontsize=7.5, color=spec.theme.text_muted,
                         ha="center", va="center", style="italic", transform=ax.transAxes)
            tracked["ocr_texts"].append((panel.panel_id, card.delta_text, t3))


# ── Side-by-side bar chart ─────────────────────────────────────────────────────

def _draw_side_by_side_bar(
    ax: plt.Axes,
    panel: PanelSpec,
    spec: DashboardSpec,
    tracked: dict[str, Any],
) -> None:
    _style_panel_axes(ax, panel, spec, tracked)
    x = np.arange(len(panel.x_labels))
    bar_series = [s for s in panel.series if s.plot_kind == "bar"]
    line_series = [s for s in panel.series if s.plot_kind == "line"]
    n_bars = len(bar_series)
    bar_w = 0.68 / max(n_bars, 1)

    la = panel.left_axis
    is_inverted = bool(la and la.scale_mode == AxisScaleMode.INVERTED)
    is_log = bool(la and la.scale_mode == AxisScaleMode.LOG10)

    for idx, s in enumerate(bar_series):
        offset = (idx - n_bars / 2 + 0.5) * bar_w
        if is_inverted and la is not None:
            # Inverted Y-axis (0 at top, vmax at bottom): anchor bars at bottom spine (vmax) rising up toward val
            bottom = la.vmax
            heights = [v - la.vmax for v in s.values]
            bars = ax.bar(
                x + offset, heights, bottom=bottom, width=bar_w,
                color=s.color, label=s.name, edgecolor="white", linewidth=0.6, zorder=2,
            )
        elif is_log and la is not None:
            base = max(la.vmin, 1.0)
            heights = [max(0.0, v - base) for v in s.values]
            bars = ax.bar(
                x + offset, heights, bottom=base, width=bar_w,
                color=s.color, label=s.name, edgecolor="white", linewidth=0.6, zorder=2,
            )
        else:
            base = la.vmin if (la and la.scale_mode == AxisScaleMode.TRUNCATED_ORIGIN) else 0.0
            heights = [v - base for v in s.values]
            bars = ax.bar(
                x + offset, heights, bottom=base, width=bar_w,
                color=s.color, label=s.name, edgecolor="white", linewidth=0.6, zorder=2,
            )
        for p_idx, rect in enumerate(bars):
            tracked["bars"].append((panel.panel_id, s.series_id, p_idx, s.color, rect))

    for s in line_series:
        ax.plot(x, s.values, color=s.color, linestyle=s.linestyle, marker=s.marker,
                markersize=6, linewidth=2.0, label=s.name, zorder=4)

    ax.set_xticks(x)
    rot = 15 if (len(panel.x_labels) > 5 or any(len(lbl) > 9 for lbl in panel.x_labels)) else 0
    ax.set_xticklabels(panel.x_labels, fontsize=8, color=spec.theme.text_muted, rotation=rot, ha="right" if rot else "center")
    _apply_left_axis(ax, panel, spec)
    if la:
        _apply_scale_mode(ax, la)

    # Record legend before optional occlusion override
    leg = None
    if len(panel.series) > 1:
        leg = ax.legend(fontsize=8, loc=panel.legend_loc or "upper left", framealpha=0.92)

    if panel.occlusion:
        occ_leg = _draw_occlusion(ax, panel, spec, tracked)
        if occ_leg is not None:
            leg = occ_leg

    if leg is not None:
        tracked["legends"].append((panel.panel_id, leg))


# ── Dual-axis combo ───────────────────────────────────────────────────────────

def _draw_dual_axis_combo(
    ax: plt.Axes,
    panel: PanelSpec,
    spec: DashboardSpec,
    tracked: dict[str, Any],
) -> None:
    _style_panel_axes(ax, panel, spec, tracked)
    x = np.arange(len(panel.x_labels))

    bar_series = [s for s in panel.series if s.plot_kind == "bar"]
    line_series = [s for s in panel.series if s.plot_kind == "line"]

    for s in bar_series:
        bars = ax.bar(x, s.values, width=0.52, color=s.color, label=s.name,
                      edgecolor="white", linewidth=0.6, zorder=2)
        for p_idx, rect in enumerate(bars):
            tracked["bars"].append((panel.panel_id, s.series_id, p_idx, s.color, rect))

    ax.set_xticks(x)
    ax.set_xticklabels(panel.x_labels, fontsize=8, color=spec.theme.text_muted)
    _apply_left_axis(ax, panel, spec)
    # Subtle minor ticks on left axis for accurate visual estimation
    if panel.left_axis and panel.left_axis.tick_step:
        ax.yaxis.set_minor_locator(mticker.MultipleLocator(panel.left_axis.tick_step / 2.0))
        ax.grid(axis="y", which="minor", color=spec.theme.grid_color, linewidth=0.35, linestyle=":", alpha=0.55)

    if line_series:
        ax2 = ax.twinx()
        ax2.set_facecolor("none")
        for s in line_series:
            line, = ax2.plot(
                x, s.values, color=s.color, linestyle=s.linestyle, marker=s.marker,
                markersize=6.5, linewidth=2.2, label=s.name, zorder=5,
                markeredgecolor="white", markeredgewidth=0.8,
            )
            for p_idx, (px, py) in enumerate(zip(x, s.values)):
                tracked["points"].append((panel.panel_id, s.series_id, p_idx, s.color, ax2, float(px), float(py)))

        if panel.right_axis:
            ax2.set_ylim(panel.right_axis.vmin, panel.right_axis.vmax)
            ax2.set_ylabel(panel.right_axis.label, fontsize=8.5, color=line_series[0].color, fontweight="bold")
            if panel.right_axis.tick_step:
                ax2.yaxis.set_major_locator(mticker.MultipleLocator(panel.right_axis.tick_step))
                ax2.yaxis.set_minor_locator(mticker.MultipleLocator(panel.right_axis.tick_step / 2.0))
            ax2.tick_params(axis="y", colors=line_series[0].color, labelsize=7.5)
            for spine in ["top"]:
                ax2.spines[spine].set_visible(False)

        for th in panel.thresholds:
            target_ax = ax2 if th.axis_side == "right" else ax
            target_ax.axhline(y=th.value, color=th.color, linestyle=th.linestyle,
                              linewidth=1.5, label=th.label, zorder=4)

        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        leg = ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5,
                        loc=panel.legend_loc or "upper left", framealpha=0.90)
        tracked["legends"].append((panel.panel_id, leg))


# ── Multi-line chart ──────────────────────────────────────────────────────────

def _draw_multi_line(
    ax: plt.Axes,
    panel: PanelSpec,
    spec: DashboardSpec,
    tracked: dict[str, Any],
) -> None:
    _style_panel_axes(ax, panel, spec, tracked)
    x = np.arange(len(panel.x_labels))
    hidden = set(panel.hide_legend_series_ids)

    for s in panel.series:
        label = s.name if s.series_id not in hidden else "_nolegend_"
        ax.plot(
            x, s.values, color=s.color, linestyle=s.linestyle, marker=s.marker,
            markersize=6.5, linewidth=2.0, label=label, zorder=3,
            markeredgecolor="white", markeredgewidth=0.6,
        )
        for p_idx, (px, py) in enumerate(zip(x, s.values)):
            tracked["points"].append((panel.panel_id, s.series_id, p_idx, s.color, ax, float(px), float(py)))

    ax.set_xticks(x)
    ax.set_xticklabels(panel.x_labels, fontsize=8, color=spec.theme.text_muted)
    _apply_left_axis(ax, panel, spec)
    if panel.left_axis and panel.left_axis.tick_step:
        ax.yaxis.set_minor_locator(mticker.MultipleLocator(panel.left_axis.tick_step / 2.0))
        ax.grid(axis="y", which="minor", color=spec.theme.grid_color, linewidth=0.35, linestyle=":", alpha=0.5)

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        leg = ax.legend(fontsize=7.5, loc=panel.legend_loc or "upper left", framealpha=0.90)
        tracked["legends"].append((panel.panel_id, leg))

    if panel.occlusion:
        _draw_occlusion(ax, panel, spec, tracked)


# ── Stacked bar ───────────────────────────────────────────────────────────────

def _draw_stacked_bar(
    ax: plt.Axes,
    panel: PanelSpec,
    spec: DashboardSpec,
    tracked: dict[str, Any],
) -> None:
    _style_panel_axes(ax, panel, spec, tracked)
    x = np.arange(len(panel.x_labels))
    bottoms = np.zeros(len(panel.x_labels))

    for s in panel.series:
        vals = np.array(s.values)
        bars = ax.bar(x, vals, bottom=bottoms, width=0.52, color=s.color, label=s.name,
                      edgecolor="white", linewidth=0.6, zorder=2)
        for p_idx, rect in enumerate(bars):
            tracked["bars"].append((panel.panel_id, s.series_id, p_idx, s.color, rect))
        bottoms += vals

    ax.set_xticks(x)
    ax.set_xticklabels(panel.x_labels, fontsize=8, color=spec.theme.text_muted)
    _apply_left_axis(ax, panel, spec)
    if panel.left_axis and panel.left_axis.tick_step:
        ax.yaxis.set_minor_locator(mticker.MultipleLocator(panel.left_axis.tick_step / 2.0))
        ax.grid(axis="y", which="minor", color=spec.theme.grid_color, linewidth=0.35, linestyle=":", alpha=0.5)
    leg = ax.legend(fontsize=7.5, loc=panel.legend_loc or "upper left", framealpha=0.90)
    tracked["legends"].append((panel.panel_id, leg))


# ── Waterfall bridge ─────────────────────────────────────────────────────────

def _draw_waterfall(
    ax: plt.Axes,
    panel: PanelSpec,
    spec: DashboardSpec,
    tracked: dict[str, Any],
) -> None:
    _style_panel_axes(ax, panel, spec, tracked)
    if not panel.series:
        return
    s = panel.series[0]
    n = len(s.values)
    labels = panel.x_labels[:n]
    x = np.arange(n)

    running = 0.0
    bottoms = []
    heights = []
    colors = []
    hatches = []

    for i, v in enumerate(s.values):
        flags = s.point_flags.get(i, [])
        if i == 0:
            bottoms.append(0.0)
            heights.append(v)
            colors.append(spec.theme.palette[0])
            hatches.append("////" if "hatched" in flags else "")
            running = v
        elif i == n - 1:
            bottoms.append(0.0)
            heights.append(v)
            colors.append(spec.theme.palette[0])
            hatches.append("")
        else:
            if v >= 0:
                bottoms.append(running)
                heights.append(v)
                colors.append(spec.theme.accent_positive)
            else:
                bottoms.append(running + v)
                heights.append(abs(v))
                colors.append(spec.theme.accent_negative)
            hatches.append("////" if "hatched" in flags else "")
            running += v

    for i in range(n):
        flags = s.point_flags.get(i, [])
        is_red = "red_border" in flags
        is_hatched = "hatched" in flags
        edgecolor = "#DC2626" if is_red else ("#0F172A" if is_hatched else "white")
        linewidth = 2.8 if is_red else (1.0 if is_hatched else 0.6)
        bars = ax.bar(
            x[i], heights[i], bottom=bottoms[i], width=0.54, color=colors[i],
            edgecolor=edgecolor, linewidth=linewidth, hatch=hatches[i], zorder=3,
        )
        for rect in bars:
            tracked["bars"].append((panel.panel_id, s.series_id, i, colors[i], rect))

        label_y = bottoms[i] + heights[i] + 3.0
        sign = "+" if (0 < i < n - 1 and s.values[i] >= 0) else ""
        t = ax.text(x[i], label_y, f"{sign}{s.values[i]:.0f}", ha="center", va="bottom",
                    fontsize=7.5, color=spec.theme.text_primary, fontweight="bold")
        tracked["ocr_texts"].append((panel.panel_id, f"{sign}{s.values[i]:.0f}", t))

    # Connector lines across every transition including into Reported End
    running = s.values[0]
    for i in range(1, n):
        ax.plot([x[i - 1] + 0.27, x[i] - 0.27], [running, running],
                color=spec.theme.text_muted, linewidth=0.8, linestyle="--", zorder=2)
        if i < n - 1:
            running += s.values[i]

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5, color=spec.theme.text_muted, rotation=22, ha="right")
    _apply_left_axis(ax, panel, spec)

    legend_patches = [
        mpatches.Patch(facecolor=spec.theme.accent_positive, hatch="////", edgecolor="#0F172A",
                       label="Pro-Forma (Hatched / Unaudited)"),
        mpatches.Patch(facecolor="white", edgecolor="#DC2626", linewidth=2.5, label="Audit Flagged (Red Border)"),
    ]
    leg = ax.legend(handles=legend_patches, fontsize=7.5, loc="upper right", framealpha=0.92)
    tracked["legends"].append((panel.panel_id, leg))


# ── Summary table ─────────────────────────────────────────────────────────────

def _draw_summary_table(
    ax: plt.Axes,
    panel: PanelSpec,
    spec: DashboardSpec,
    tracked: dict[str, Any],
) -> None:
    ax.set_facecolor(spec.theme.panel_bg)
    title_obj = ax.set_title(panel.title, fontsize=10, fontweight="bold", color=spec.theme.text_primary, pad=22)
    tracked["ocr_texts"].append((panel.panel_id, panel.title, title_obj))
    ax.axis("off")

    if not panel.table:
        return

    cell_text = panel.table.rows
    col_labels = [h.replace("Reported Total ($M)", "Reported ($M)") for h in panel.table.headers]
    max_lens = [max([len(col_labels[j])] + [len(r[j]) for r in cell_text]) for j in range(len(col_labels))]
    total_len = max(1, sum(max_lens))
    col_widths = [max(0.14, ml / total_len) for ml in max_lens]
    w_sum = sum(col_widths)
    col_widths = [w / w_sum for w in col_widths]

    tbl = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        colWidths=col_widths,
        loc="center",
        cellLoc="center",
        colLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.2)
    tbl.scale(1.0, 1.55)

    for j, h in enumerate(col_labels):
        cell = tbl[0, j]
        cell.set_facecolor(spec.theme.palette[0])
        cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor(spec.theme.panel_border)
        tracked["table_cells"].append((panel.panel_id, h, cell))
        tracked["ocr_texts"].append((panel.panel_id, h, cell.get_text()))

    for i, row in enumerate(cell_text):
        for j, val in enumerate(row):
            cell = tbl[i + 1, j]
            cell.set_facecolor(spec.theme.panel_bg if i % 2 == 0 else spec.theme.fig_bg)
            cell.set_text_props(color=spec.theme.text_primary)
            cell.set_edgecolor(spec.theme.panel_border)
            tracked["table_cells"].append((panel.panel_id, val, cell))
            tracked["ocr_texts"].append((panel.panel_id, val, cell.get_text()))

    if panel.subtitle:
        sub_obj = ax.text(0.5, 1.01, panel.subtitle, fontsize=7.5, color=spec.theme.text_muted,
                          ha="center", transform=ax.transAxes)
        tracked["ocr_texts"].append((panel.panel_id, panel.subtitle, sub_obj))


# ── Shared helpers ────────────────────────────────────────────────────────────

def _style_panel_axes(
    ax: plt.Axes,
    panel: PanelSpec,
    spec: DashboardSpec,
    tracked: dict[str, Any],
) -> None:
    ax.set_facecolor(spec.theme.panel_bg)
    title_obj = ax.set_title(panel.title, fontsize=10, fontweight="bold", color=spec.theme.text_primary, pad=22)
    tracked["ocr_texts"].append((panel.panel_id, panel.title, title_obj))
    if panel.subtitle:
        sub_obj = ax.text(0.5, 1.015, panel.subtitle, fontsize=7.5, color=spec.theme.text_muted,
                          ha="center", transform=ax.transAxes)
        tracked["ocr_texts"].append((panel.panel_id, panel.subtitle, sub_obj))
    for spine_name, spine in ax.spines.items():
        if spine_name == "top":
            spine.set_visible(False)
        else:
            spine.set_color(spec.theme.panel_border)
            spine.set_linewidth(0.75)
    ax.tick_params(colors=spec.theme.text_muted, labelsize=7.5)
    ax.grid(axis="y", color=spec.theme.grid_color, linewidth=0.6, alpha=0.8)


def _apply_left_axis(ax: plt.Axes, panel: PanelSpec, spec: DashboardSpec) -> None:
    if panel.left_axis:
        la = panel.left_axis
        ax.set_ylabel(la.label, fontsize=8.5, color=spec.theme.text_muted, fontweight="bold")
        if la.scale_mode != AxisScaleMode.LOG10:
            ax.set_ylim(la.vmin, la.vmax)
        if la.tick_step and la.scale_mode != AxisScaleMode.LOG10:
            ax.yaxis.set_major_locator(mticker.MultipleLocator(la.tick_step))


def _apply_scale_mode(ax: plt.Axes, axis_spec: Any) -> None:
    if axis_spec.scale_mode == AxisScaleMode.TRUNCATED_ORIGIN:
        ax.set_ylim(axis_spec.vmin, axis_spec.vmax)
    elif axis_spec.scale_mode == AxisScaleMode.INVERTED:
        ax.set_ylim(axis_spec.vmax, axis_spec.vmin)
    elif axis_spec.scale_mode == AxisScaleMode.LOG10:
        ax.set_yscale("log")
        ax.set_ylim(axis_spec.vmin, axis_spec.vmax)
        ax.grid(axis="y", which="both", linewidth=0.45, alpha=0.65)


def _draw_occlusion(
    ax: plt.Axes,
    panel: PanelSpec,
    spec: DashboardSpec,
    tracked: dict[str, Any],
) -> Any:
    occ = panel.occlusion
    if not occ:
        return None
    if occ.kind == "redacted_stamp" and occ.target_period_index is not None:
        idx = occ.target_period_index
        ylim = ax.get_ylim()
        y_span = ylim[1] - ylim[0]
        target_val = panel.series[0].values[idx] if panel.series else y_span * 0.6
        # Ensure redaction stamp covers the top edge AND bulk of the target bar
        y_start = ylim[0] + y_span * 0.04
        cover_height = max(target_val * 1.12 - y_start, y_span * 0.65)
        cover_height = min(cover_height, ylim[1] - y_start - y_span * 0.02)
        rect = mpatches.FancyBboxPatch(
            (idx - 0.42, y_start),
            0.84,
            cover_height,
            boxstyle="round,pad=0.02",
            facecolor="#0F172A",
            edgecolor="#EF4444",
            linewidth=1.5,
            alpha=0.96,
            zorder=10,
        )
        ax.add_patch(rect)
        t = ax.text(
            idx, y_start + cover_height * 0.5, occ.label_text.replace(" / ", "\n"),
            ha="center", va="center", fontsize=7.5, color="white",
            fontweight="bold", rotation=12, zorder=11,
        )
        tracked["occlusion_boxes"].append((panel.panel_id, rect))
        tracked["ocr_texts"].append((panel.panel_id, occ.label_text, t))
        return None

    if occ.kind == "legend_overlap" and occ.target_period_index is not None:
        idx = occ.target_period_index
        target_val = panel.series[0].values[idx] if panel.series else 80.0
        ylim = ax.get_ylim()
        xlim = ax.get_xlim()
        x_frac = (idx - xlim[0]) / max(1e-6, xlim[1] - xlim[0])
        # Center the opaque legend box directly over the TOP EDGE of the target bar so height is obscured
        y_frac = min(0.88, max(0.18, (target_val - ylim[0]) / max(1e-6, ylim[1] - ylim[0])))
        leg = ax.legend(
            title="Legend Overlay",
            title_fontsize=8.5,
            fontsize=8.5,
            loc="center",
            bbox_to_anchor=(x_frac, y_frac),
            framealpha=0.99,
            facecolor=spec.theme.panel_bg,
            edgecolor=spec.theme.accent_alert,
            borderpad=1.6,
            fancybox=True,
        )
        leg.set_zorder(12)
        tracked["occlusion_boxes"].append((panel.panel_id, leg))
        return leg

    if occ.kind == "clipped_axis" and occ.target_period_index is not None:
        idx = occ.target_period_index
        ylim = ax.get_ylim()
        # Visually show open/jagged clip at top edge without leaking the numeric answer
        ax.spines["top"].set_visible(True)
        ax.spines["top"].set_linestyle("--")
        ax.spines["top"].set_color(spec.theme.accent_alert)
        ax.plot(
            [idx - 0.25, idx, idx + 0.25],
            [ylim[1] * 0.94, ylim[1] * 0.985, ylim[1] * 0.94],
            color="white", linewidth=2.0, zorder=10,
        )
        rect = mpatches.Rectangle((idx - 0.35, ylim[1] * 0.90), 0.70, ylim[1] * 0.10, alpha=0.0)
        ax.add_patch(rect)
        tracked["occlusion_boxes"].append((panel.panel_id, rect))
        return None

    return None


# ── Layout extraction ─────────────────────────────────────────────────────────

def _mpl_bbox_to_px(bbox_disp: Any, canvas_w: int, canvas_h: int) -> BBoxPx:
    x0 = max(0.0, min(float(canvas_w), float(bbox_disp.x0)))
    x1 = max(0.0, min(float(canvas_w), float(bbox_disp.x1)))
    y0 = max(0.0, min(float(canvas_h), float(canvas_h - bbox_disp.y1)))
    y1 = max(0.0, min(float(canvas_h), float(canvas_h - bbox_disp.y0)))
    return BBoxPx(x0=round(x0, 1), y0=round(y0, 1), x1=round(max(x0, x1), 1), y1=round(max(y0, y1), 1))


def _extract_layout_registry(
    spec: DashboardSpec,
    tracked: dict[str, Any],
    renderer: Any,
    canvas_w: int,
    canvas_h: int,
) -> LayoutRegistry:
    elements: list[RenderedElement] = []
    ocr_tokens: list[dict[str, Any]] = []

    for i, (panel_id, series_id, p_idx, color, rect) in enumerate(tracked["bars"]):
        bbox = _mpl_bbox_to_px(rect.get_window_extent(renderer), canvas_w, canvas_h)
        elements.append(RenderedElement(
            element_id=f"{panel_id}_{series_id}_bar_{p_idx}_{i}",
            panel_id=panel_id,
            kind="bar",
            series_id=series_id,
            period_index=p_idx,
            color_hex=color,
            bbox=bbox,
        ))

    for i, (panel_id, series_id, p_idx, color, ax_obj, px, py) in enumerate(tracked["points"]):
        disp_x, disp_y = ax_obj.transData.transform((px, py))
        r = 7.0
        bbox = BBoxPx(
            x0=round(max(0.0, disp_x - r), 1),
            y0=round(max(0.0, canvas_h - disp_y - r), 1),
            x1=round(min(float(canvas_w), disp_x + r), 1),
            y1=round(min(float(canvas_h), canvas_h - disp_y + r), 1),
        )
        elements.append(RenderedElement(
            element_id=f"{panel_id}_{series_id}_pt_{p_idx}_{i}",
            panel_id=panel_id,
            kind="point",
            series_id=series_id,
            period_index=p_idx,
            color_hex=color,
            bbox=bbox,
        ))

    for panel_id, card_id, text, ax_obj in tracked["kpi_cards"]:
        bbox = _mpl_bbox_to_px(ax_obj.get_window_extent(renderer), canvas_w, canvas_h)
        elements.append(RenderedElement(
            element_id=f"{panel_id}_{card_id}",
            panel_id=panel_id,
            kind="kpi_card",
            text=text,
            bbox=bbox,
        ))

    for i, (panel_id, leg_obj) in enumerate(tracked["legends"]):
        frame = leg_obj.get_frame()
        bbox = _mpl_bbox_to_px(frame.get_window_extent(renderer), canvas_w, canvas_h)
        elements.append(RenderedElement(
            element_id=f"{panel_id}_legend_{i}",
            panel_id=panel_id,
            kind="legend_text",
            bbox=bbox,
        ))

    for i, (panel_id, artist) in enumerate(tracked["occlusion_boxes"]):
        win_ext = artist.get_frame().get_window_extent(renderer) if hasattr(artist, "get_frame") else artist.get_window_extent(renderer)
        bbox = _mpl_bbox_to_px(win_ext, canvas_w, canvas_h)
        elements.append(RenderedElement(
            element_id=f"{panel_id}_occlusion_{i}",
            panel_id=panel_id,
            kind="occlusion_box",
            bbox=bbox,
        ))

    for i, (panel_id, text, text_artist) in enumerate(tracked["ocr_texts"]):
        try:
            bbox = _mpl_bbox_to_px(text_artist.get_window_extent(renderer), canvas_w, canvas_h)
            ocr_tokens.append({
                "panel_id": panel_id,
                "text": str(text),
                "bbox": bbox.model_dump(),
            })
        except Exception:
            ocr_tokens.append({"panel_id": panel_id, "text": str(text)})

    return LayoutRegistry(
        dashboard_id=spec.dashboard_id,
        image_width=int(canvas_w),
        image_height=int(canvas_h),
        elements=elements,
        ocr_tokens=ocr_tokens,
    )


# ── Degradation (scan/camera effects for tier 3) ──────────────────────────────

def _apply_degradation(img_path: Path, spec: DashboardSpec) -> Path:
    deg = spec.degradation
    img = Image.open(img_path).convert("RGB")

    if deg.rotation_deg != 0:
        fill = (20, 25, 38) if spec.theme.theme_name == "terminal_dark" else (245, 245, 240)
        img = img.rotate(deg.rotation_deg, resample=Image.BICUBIC, expand=False, fillcolor=fill)

    if deg.blur_radius > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=deg.blur_radius))

    if deg.contrast_scale != 1.0:
        img = ImageEnhance.Contrast(img).enhance(deg.contrast_scale)

    if deg.scan_noise_std > 0:
        arr = np.array(img, dtype=np.float32)
        noise = np.random.default_rng(spec.seed).normal(0, deg.scan_noise_std, arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)

    if deg.vignette_strength > 0:
        w, h = img.size
        Y, X = np.ogrid[:h, :w]
        cx, cy = w / 2, h / 2
        r_max = math.sqrt(cx ** 2 + cy ** 2)
        dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2) / r_max
        vignette = 1.0 - deg.vignette_strength * (dist ** 2)
        arr = np.array(img, dtype=np.float32) * vignette[:, :, np.newaxis]
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    if deg.jpeg_quality:
        # Apply realistic JPEG compression artifacts while keeping canonical .png path consistent with LayoutRegistry
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=deg.jpeg_quality)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")

    img.save(str(img_path), "PNG")
    return img_path
