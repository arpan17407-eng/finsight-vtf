from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class TaskFamily(str, Enum):
    DUAL_AXIS_CROSS_READ = "dual_axis_cross_read"
    AXIS_DISTORTION_AUDIT = "axis_distortion_audit"
    CROSS_PANEL_RECONCILIATION = "cross_panel_reconciliation"
    DENSE_LEGEND_SERIES_TRACING = "dense_legend_series_tracing"
    VISUAL_ANOMALY_AND_WATERFALL = "visual_anomaly_and_waterfall"
    ABSTENTION_AND_OCCLUSION = "abstention_and_occlusion"


class DifficultyTier(str, Enum):
    TIER_1_CLEAN = "tier_1_clean"
    TIER_2_DENSE = "tier_2_dense"
    TIER_3_DEGRADED = "tier_3_degraded"


class AnswerType(str, Enum):
    NUMERIC = "numeric"
    EXACT_STR = "exact_str"
    ORDERED_LIST = "ordered_list"
    STRUCTURED_JSON = "structured_json"
    ABSTENTION = "abstention"


class AxisScaleMode(str, Enum):
    LINEAR_ZERO = "linear_zero"
    TRUNCATED_ORIGIN = "truncated_origin"
    INVERTED = "inverted"
    LOG10 = "log10"


class ChartType(str, Enum):
    DUAL_AXIS_COMBO = "dual_axis_combo"
    SIDE_BY_SIDE_BAR = "side_by_side_bar"
    MULTI_LINE = "multi_line"
    WATERFALL_BRIDGE = "waterfall_bridge"
    STACKED_BAR = "stacked_bar"
    KPI_STRIP = "kpi_strip"
    SUMMARY_TABLE = "summary_table"


class ThemeSpec(BaseModel):
    theme_name: str
    fig_bg: str
    panel_bg: str
    panel_border: str
    text_primary: str
    text_muted: str
    grid_color: str
    palette: list[str]
    accent_alert: str = "#DC2626"
    accent_positive: str = "#059669"
    accent_negative: str = "#E11D48"


class DegradationSpec(BaseModel):
    enabled: bool = False
    rotation_deg: float = 0.0
    jpeg_quality: int | None = None
    blur_radius: float = 0.0
    vignette_strength: float = 0.0
    contrast_scale: float = 1.0
    scan_noise_std: float = 0.0


class SeriesSpec(BaseModel):
    series_id: str
    name: str
    unit: str = ""
    values: list[float]
    axis_side: Literal["left", "right"] = "left"
    plot_kind: Literal["bar", "line", "waterfall_step", "stacked_bar"] = "bar"
    color: str = "#2563EB"
    linestyle: str = "-"
    marker: str = "o"
    point_flags: dict[int, list[str]] = Field(default_factory=dict)


class AxisSpec(BaseModel):
    label: str
    unit: str = ""
    scale_mode: AxisScaleMode = AxisScaleMode.LINEAR_ZERO
    vmin: float
    vmax: float
    tick_step: float | None = None
    inverted: bool = False
    clipped_max: float | None = None


class ThresholdSpec(BaseModel):
    label: str
    value: float
    axis_side: Literal["left", "right"] = "left"
    color: str = "#DC2626"
    linestyle: str = "--"


class KpiCardSpec(BaseModel):
    card_id: str
    title: str
    display_value: str
    numeric_value: float | None = None
    unit: str = ""
    delta_text: str = ""
    status: Literal["normal", "warning", "alert"] = "normal"


class TableSpec(BaseModel):
    headers: list[str]
    rows: list[list[str]]
    highlight_cells: list[tuple[int, int, str]] = Field(default_factory=list)


class OcclusionSpec(BaseModel):
    kind: Literal[
        "legend_overlap",
        "redacted_stamp",
        "clipped_axis",
        "missing_legend_entry",
    ]
    target_panel_id: str
    target_series_id: str | None = None
    target_period_index: int | None = None
    box_frac: tuple[float, float, float, float] | None = None
    label_text: str = ""


class PanelSpec(BaseModel):
    panel_id: str
    title: str
    subtitle: str = ""
    chart_type: ChartType
    grid_slot: tuple[int, int, int, int]
    x_labels: list[str] = Field(default_factory=list)
    series: list[SeriesSpec] = Field(default_factory=list)
    left_axis: AxisSpec | None = None
    right_axis: AxisSpec | None = None
    thresholds: list[ThresholdSpec] = Field(default_factory=list)
    kpi_cards: list[KpiCardSpec] = Field(default_factory=list)
    table: TableSpec | None = None
    legend_loc: str = "upper left"
    hide_legend_series_ids: list[str] = Field(default_factory=list)
    occlusion: OcclusionSpec | None = None


class DashboardSpec(BaseModel):
    dashboard_id: str
    seed: int
    family: TaskFamily
    tier: DifficultyTier
    company_name: str
    report_period: str
    currency: str = "USD"
    title: str
    subtitle: str
    grid_rows: int = 10
    grid_cols: int = 12
    width_px: int = 1600
    height_px: int = 1000
    dpi: int = 125
    theme: ThemeSpec
    degradation: DegradationSpec = Field(default_factory=DegradationSpec)
    panels: list[PanelSpec]
    ground_truth_notes: dict[str, Any] = Field(default_factory=dict)


class BBoxPx(BaseModel):
    """Bounding box in top-left origin image pixel coordinates."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def area(self) -> float:
        return self.width * self.height

    def intersection_area(self, other: BBoxPx) -> float:
        ix0 = max(self.x0, other.x0)
        iy0 = max(self.y0, other.y0)
        ix1 = min(self.x1, other.x1)
        iy1 = min(self.y1, other.y1)
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        return (ix1 - ix0) * (iy1 - iy0)

    def iou(self, other: BBoxPx) -> float:
        inter = self.intersection_area(other)
        if inter <= 0.0:
            return 0.0
        union = self.area + other.area - inter
        return inter / union if union > 0.0 else 0.0

    def overlap_fraction_of_self(self, other: BBoxPx) -> float:
        if self.area <= 0.0:
            return 0.0
        return self.intersection_area(other) / self.area


class RenderedElement(BaseModel):
    element_id: str
    panel_id: str
    kind: Literal[
        "bar",
        "point",
        "legend_swatch",
        "legend_text",
        "axis_tick",
        "axis_label",
        "kpi_card",
        "table_cell",
        "occlusion_box",
        "threshold_line",
        "title",
    ]
    series_id: str | None = None
    period_index: int | None = None
    text: str | None = None
    color_hex: str | None = None
    bbox: BBoxPx


class LayoutRegistry(BaseModel):
    dashboard_id: str
    image_width: int
    image_height: int
    elements: list[RenderedElement] = Field(default_factory=list)
    ocr_tokens: list[dict[str, Any]] = Field(default_factory=list)


class VerifierSpec(BaseModel):
    answer_type: AnswerType
    abs_tolerance: float | None = None
    rel_tolerance: float | None = None
    unit: str | None = None
    case_sensitive: bool = False
    required_keys: list[str] = Field(default_factory=list)
    abstention_reason: str | None = None


class TaskRecord(BaseModel):
    task_id: str
    seed: int
    family: TaskFamily
    tier: DifficultyTier
    capability_tested: str
    image_path: str
    question: str
    answer_format_hint: str
    reference_answer: Any
    verifier: VerifierSpec
    evidence_element_ids: list[str] = Field(default_factory=list)
    evidence_regions: list[BBoxPx] = Field(default_factory=list)
    why_visual_required: str
    real_world_impact: str
    dashboard_spec_path: str
    layout_path: str


class GateCheckResult(BaseModel):
    gate_name: str
    passed: bool
    score: float
    details: str


class TaskValidationReport(BaseModel):
    task_id: str
    passed: bool
    gates: list[GateCheckResult]


class EvalPrediction(BaseModel):
    task_id: str
    family: TaskFamily
    tier: DifficultyTier
    model_id: str
    mode: Literal["baseline", "simulated_dry_run", "live"]
    raw_response: str
    parsed_answer: Any
    correct: bool
    score: float
    failure_mode: str | None = None
    latency_ms: float = 0.0
    error: str | None = None
