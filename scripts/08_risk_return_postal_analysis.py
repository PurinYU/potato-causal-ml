#!/usr/bin/env python3
"""
risk_return_postal_analysis.py
================================


For each postal code, the script combines:

1. Observed exposure frequency
   The percentage of observed years in which the selected seasonal water
   deficit/excess variable was at or below the stage-specific exposure threshold.

2. Estimated marginal yield return
   The arithmetic mean of the postal-code marginal-return values within the
   stage-specific decision range. Marginal returns are read directly from the
   smoothed curve file exported by ``dose_response_marginal_analysis.py``; they
   are not recomputed in this script.

The seasonal setting controls the treatment variable, decision range, labels,
default paths, and output names.

Default inputs
--------------
Observed postal-year dataset:
    data_path/merged_yield_climate_soil.csv

Smoothed postal curves and marginal returns from the preceding script:
    outputs/dose_response_analysis/{STAGE}/
        {STAGE}_postal_smoothed_marginal_returns.csv

Postal-to-region mapping:
    data_path/postal_grouped.csv

Expected columns
----------------
Observed dataset:
    PostalCode
    Year                         recommended; required for strict postal-year checks
    {STAGE} Water Def Excess

Smoothed curve file:
    PostalCode
    t
    marginal_return

Grouping file:
    Group
    Postal Code                  ``PostalCode`` is also accepted

Examples
--------
    python risk_return_postal_analysis.py --stage MS

    python risk_return_postal_analysis.py \
        --stage MS \
        --observed-path data_path/merged_yield_climate_soil.csv \
        --group-path data_path/postal_grouped.csv

    python risk_return_postal_analysis.py \
        --stage MS \
        --risk-threshold 25 \
        --return-threshold 0.025 \
        --no-postal-labels

Default outputs
---------------
Under ``outputs/risk_return/{STAGE}/``:

    {STAGE}_postal_level_risk_return_summary.csv
    {STAGE}_postal_level_risk_return_decision_plot.png
    {STAGE}_postal_level_risk_return_report.json

Methodological notes
--------------------
* Exposure frequency is descriptive and is calculated from the observed
  postal-year panel, not from counterfactual curves.
* The exposure threshold is the upper endpoint of the configured decision
  range unless explicitly overridden.
* The plotted vertical and horizontal reference lines are decision aids rather
  than statistically estimated cutoffs.
* Region colors and marker shapes are both used so the figure remains readable
  when printed in grayscale.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, MultipleLocator


LOGGER = logging.getLogger("risk_return_postal_analysis")
VALID_STAGES = ("SS", "MS", "LS")

POSTAL_COLUMN = "PostalCode"
YEAR_COLUMN = "Year"
GROUP_COLUMN = "Group"
TREATMENT_GRID_COLUMN = "t"
MARGINAL_RETURN_COLUMN = "marginal_return"


@dataclass(frozen=True)
class StageSettings:
    """Stage-specific variables and decision settings."""

    stage: str
    short_display: str
    long_display: str
    treatment: str
    decision_start: float
    decision_end: float

    @property
    def default_exposure_threshold(self) -> float:
        return max(self.decision_start, self.decision_end)


STAGE_SETTINGS: dict[str, StageSettings] = {
    "SS": StageSettings(
        stage="SS",
        short_display="ES",
        long_display="Early-season",
        treatment="SS Water Def Excess",
        decision_start=-60.0,
        decision_end=0.0,
    ),
    "MS": StageSettings(
        stage="MS",
        short_display="MS",
        long_display="Mid-season",
        treatment="MS Water Def Excess",
        decision_start=-150.0,
        decision_end=-100.0,
    ),
    "LS": StageSettings(
        stage="LS",
        short_display="LS",
        long_display="Late-season",
        treatment="LS Water Def Excess",
        decision_start=-50.0,
        decision_end=30.0,
    ),
}

REGION_ORDER = ["Region A", "Region B", "Region C", "Region D"]
REGION_DISPLAY_NAMES = {
    "Region A": "NW",
    "Region B": "CW",
    "Region C": "CE",
    "Region D": "Region East",
}
REGION_COLORS = {
    "Region A": "#E69F00",
    "Region B": "#56B4E9",
    "Region C": "#009E73",
    "Region D": "#CC79A7",
}
REGION_MARKERS = {
    "Region A": "o",
    "Region B": "s",
    "Region C": "^",
    "Region D": "D",
}


@dataclass(frozen=True)
class OutputPaths:
    output_dir: Path
    summary_csv: Path
    figure_png: Path
    report_json: Path


@dataclass(frozen=True)
class AnalysisSettings:
    stage: str
    treatment: str
    decision_start_mm: float
    decision_end_mm: float
    exposure_threshold_mm: float
    risk_reference_pct: float
    return_reference: float
    return_metric: str


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a postal-level irrigation risk-return plot from observed "
            "seasonal exposure and smoothed S-learner marginal returns."
        )
    )
    parser.add_argument(
        "--stage",
        choices=VALID_STAGES,
        default="MS",
        help="Seasonal treatment stage. Default: MS.",
    )
    parser.add_argument(
        "--observed-path",
        type=Path,
        default=Path("data_path/merged_yield_climate_soil.csv"),
        help=(
            "Observed postal-year dataset. Default: "
            "data_path/merged_yield_climate_soil.csv."
        ),
    )
    parser.add_argument(
        "--curve-path",
        type=Path,
        default=None,
        help=(
            "Smoothed postal marginal-return CSV. Default: "
            "outputs/dose_response_analysis/{STAGE}/"
            "{STAGE}_postal_smoothed_marginal_returns.csv."
        ),
    )
    parser.add_argument(
        "--group-path",
        type=Path,
        default=Path("data_path/postal_grouped.csv"),
        help="Postal-to-region grouping CSV. Default: data_path/postal_grouped.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Default: outputs/risk_return/{STAGE}.",
    )
    parser.add_argument(
        "--group-column",
        default=GROUP_COLUMN,
        help="Region column in the grouping file. Default: Group.",
    )
    parser.add_argument(
        "--group-postal-column",
        default=None,
        help=(
            "Postal-code column in the grouping file. When omitted, common "
            "names such as 'Postal Code' and 'PostalCode' are detected."
        ),
    )
    parser.add_argument(
        "--decision-start",
        type=float,
        default=None,
        help="Override the lower endpoint of the marginal-return decision range.",
    )
    parser.add_argument(
        "--decision-end",
        type=float,
        default=None,
        help="Override the upper endpoint of the marginal-return decision range.",
    )
    parser.add_argument(
        "--exposure-threshold",
        type=float,
        default=None,
        help=(
            "Observed water threshold in mm. Exposure is T <= threshold. "
            "Default: upper endpoint of the decision range."
        ),
    )
    parser.add_argument(
        "--risk-threshold",
        type=float,
        default=25.0,
        help="Vertical reference line in percent. Default: 25.",
    )
    parser.add_argument(
        "--return-threshold",
        type=float,
        default=0.025,
        help=(
            "Horizontal reference line in t/ac per mm. Default: 0.025. "
            "This is a decision aid, not an estimated cutoff."
        ),
    )
    parser.add_argument(
        "--dot-size",
        type=float,
        default=120.0,
        help="Scatter-point area in points squared. Default: 120.",
    )
    parser.add_argument(
        "--y-tick-interval",
        type=float,
        default=0.005,
        help="Major y-axis tick interval. Default: 0.005.",
    )
    parser.add_argument(
        "--no-postal-labels",
        action="store_true",
        help="Do not annotate points with postal-code labels.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Saved figure resolution. Default: 300 dpi.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable detailed logging.",
    )
    return parser.parse_args(argv)


def resolve_paths(args: argparse.Namespace, stage: str) -> tuple[Path, Path, Path, OutputPaths]:
    curve_path = args.curve_path or Path(
        f"outputs/dose_response_analysis/{stage}/"
        f"{stage}_postal_smoothed_marginal_returns.csv"
    )
    output_dir = args.output_dir or Path(f"outputs/risk_return/{stage}")
    paths = OutputPaths(
        output_dir=output_dir,
        summary_csv=output_dir / f"{stage}_postal_level_risk_return_summary.csv",
        figure_png=(
            output_dir / f"{stage}_postal_level_risk_return_decision_plot.png"
        ),
        report_json=(
            output_dir / f"{stage}_postal_level_risk_return_report.json"
        ),
    )
    return Path(args.observed_path), Path(curve_path), Path(args.group_path), paths


def standardize_postal_code(values: pd.Series) -> pd.Series:
    """Uppercase postal codes and remove all internal whitespace."""
    return (
        values.astype("string")
        .str.upper()
        .str.replace(r"\s+", "", regex=True)
        .str.strip()
    )


def require_columns(frame: pd.DataFrame, required: Sequence[str], source: str) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}")


def detect_group_postal_column(
    grouping: pd.DataFrame, explicitly_requested: str | None
) -> str:
    if explicitly_requested:
        if explicitly_requested not in grouping.columns:
            raise ValueError(
                f"Grouping file does not contain postal column "
                f"{explicitly_requested!r}."
            )
        return explicitly_requested
    for candidate in ("Postal Code", "PostalCode", "PostalZIP", "PostZIP"):
        if candidate in grouping.columns:
            return candidate
    raise ValueError(
        "Could not identify the postal-code column in the grouping file. "
        "Pass --group-postal-column explicitly."
    )


def load_grouping(
    path: Path,
    *,
    group_column: str,
    group_postal_column: str | None,
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Postal grouping file not found: {path}\n"
            "Copy postal_grouped.csv to data_path/ or pass --group-path."
        )
    grouping = pd.read_csv(path)
    grouping.columns = [str(column).strip() for column in grouping.columns]
    if group_column not in grouping.columns:
        raise ValueError(
            f"Grouping file is missing the group column {group_column!r}."
        )
    postal_source = detect_group_postal_column(grouping, group_postal_column)
    grouping[POSTAL_COLUMN] = standardize_postal_code(grouping[postal_source])
    grouping[group_column] = grouping[group_column].astype("string").str.strip()
    grouping = grouping[[POSTAL_COLUMN, group_column]].dropna().drop_duplicates()

    duplicated = grouping.duplicated(POSTAL_COLUMN, keep=False)
    if duplicated.any():
        conflicts = (
            grouping.loc[duplicated]
            .sort_values(POSTAL_COLUMN)
            .to_dict("records")
        )
        raise ValueError(
            "Some postal codes have more than one region assignment: "
            f"{conflicts[:10]}"
        )
    if grouping.empty:
        raise ValueError("The grouping file contains no usable assignments.")
    return grouping


def load_observed_data(path: Path, treatment: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Observed dataset not found: {path}\n"
            "Run construct_study_dataset.py first or pass --observed-path."
        )
    frame = pd.read_csv(path)
    frame.columns = [str(column).strip() for column in frame.columns]
    require_columns(frame, [POSTAL_COLUMN, treatment], "Observed dataset")

    frame[POSTAL_COLUMN] = standardize_postal_code(frame[POSTAL_COLUMN])
    frame[treatment] = pd.to_numeric(frame[treatment], errors="coerce")
    if YEAR_COLUMN in frame.columns:
        frame[YEAR_COLUMN] = pd.to_numeric(frame[YEAR_COLUMN], errors="coerce")
        duplicates = frame.duplicated([POSTAL_COLUMN, YEAR_COLUMN], keep=False)
        if duplicates.any():
            examples = frame.loc[
                duplicates, [POSTAL_COLUMN, YEAR_COLUMN]
            ].head().to_dict("records")
            raise ValueError(
                "Observed data must contain at most one row per PostalCode x Year. "
                f"Duplicate examples: {examples}"
            )

    before = len(frame)
    frame = frame.dropna(subset=[POSTAL_COLUMN, treatment]).copy()
    if len(frame) < before:
        LOGGER.warning(
            "Dropped %d observed rows with missing postal code or treatment.",
            before - len(frame),
        )
    if frame.empty:
        raise ValueError("Observed dataset contains no usable treatment observations.")
    return frame


def load_curve_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Smoothed marginal-return file not found: {path}\n"
            "Run dose_response_marginal_analysis.py first or pass --curve-path."
        )
    frame = pd.read_csv(path)
    frame.columns = [str(column).strip() for column in frame.columns]
    require_columns(
        frame,
        [POSTAL_COLUMN, TREATMENT_GRID_COLUMN, MARGINAL_RETURN_COLUMN],
        "Smoothed curve file",
    )
    frame[POSTAL_COLUMN] = standardize_postal_code(frame[POSTAL_COLUMN])
    frame[TREATMENT_GRID_COLUMN] = pd.to_numeric(
        frame[TREATMENT_GRID_COLUMN], errors="coerce"
    )
    frame[MARGINAL_RETURN_COLUMN] = pd.to_numeric(
        frame[MARGINAL_RETURN_COLUMN], errors="coerce"
    )
    before = len(frame)
    frame = frame.dropna(
        subset=[POSTAL_COLUMN, TREATMENT_GRID_COLUMN, MARGINAL_RETURN_COLUMN]
    ).copy()
    if len(frame) < before:
        LOGGER.warning(
            "Dropped %d curve rows with missing key values.", before - len(frame)
        )

    duplicated = frame.duplicated(
        [POSTAL_COLUMN, TREATMENT_GRID_COLUMN], keep=False
    )
    if duplicated.any():
        examples = frame.loc[
            duplicated, [POSTAL_COLUMN, TREATMENT_GRID_COLUMN]
        ].head().to_dict("records")
        raise ValueError(
            "Curve data contains duplicate PostalCode x t rows. "
            f"Examples: {examples}"
        )
    if frame.empty:
        raise ValueError("Smoothed curve file contains no usable rows.")
    return frame.sort_values([POSTAL_COLUMN, TREATMENT_GRID_COLUMN]).reset_index(
        drop=True
    )


def merge_region_assignments(
    frame: pd.DataFrame,
    grouping: pd.DataFrame,
    *,
    group_column: str,
    source_name: str,
) -> pd.DataFrame:
    merged = frame.merge(
        grouping,
        on=POSTAL_COLUMN,
        how="left",
        validate="many_to_one",
    )
    unmatched = sorted(
        merged.loc[merged[group_column].isna(), POSTAL_COLUMN]
        .dropna()
        .unique()
        .tolist()
    )
    if unmatched:
        LOGGER.warning(
            "%s contains postal codes without region assignments: %s",
            source_name,
            unmatched,
        )
    merged = merged.dropna(subset=[group_column]).copy()
    if merged.empty:
        raise ValueError(
            f"No rows from {source_name} matched the postal grouping table."
        )
    return merged


def calculate_exposure_summary(
    observed: pd.DataFrame,
    *,
    treatment: str,
    exposure_threshold: float,
    group_column: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for postal_code, postal_frame in observed.groupby(POSTAL_COLUMN, sort=True):
        regions = postal_frame[group_column].dropna().unique()
        if len(regions) != 1:
            raise ValueError(
                f"Postal code {postal_code} has inconsistent region labels: {regions}."
            )
        values = postal_frame[treatment].dropna().astype(float)
        n_observations = int(len(values))
        n_exposed = int((values <= exposure_threshold).sum())
        if YEAR_COLUMN in postal_frame.columns:
            n_years = int(postal_frame.loc[values.index, YEAR_COLUMN].nunique())
        else:
            n_years = n_observations

        rows.append(
            {
                POSTAL_COLUMN: postal_code,
                group_column: str(regions[0]),
                "region_display": REGION_DISPLAY_NAMES.get(
                    str(regions[0]), str(regions[0])
                ),
                "n_observed_years": n_years,
                "n_exposed_years": n_exposed,
                "exposure_threshold_mm": float(exposure_threshold),
                "exposure_frequency_pct": (
                    100.0 * n_exposed / n_observations
                    if n_observations > 0
                    else np.nan
                ),
                "mean_observed_water_def_excess_mm": float(values.mean()),
                "median_observed_water_def_excess_mm": float(values.median()),
                "minimum_observed_water_def_excess_mm": float(values.min()),
                "maximum_observed_water_def_excess_mm": float(values.max()),
            }
        )
    return pd.DataFrame(rows)


def calculate_return_summary(
    curves: pd.DataFrame,
    *,
    decision_start: float,
    decision_end: float,
    group_column: str,
) -> pd.DataFrame:
    lower = min(decision_start, decision_end)
    upper = max(decision_start, decision_end)
    rows: list[dict[str, Any]] = []

    for postal_code, postal_frame in curves.groupby(POSTAL_COLUMN, sort=True):
        regions = postal_frame[group_column].dropna().unique()
        if len(regions) != 1:
            raise ValueError(
                f"Postal code {postal_code} has inconsistent region labels: {regions}."
            )
        postal_frame = postal_frame.sort_values(TREATMENT_GRID_COLUMN)
        decision_frame = postal_frame.loc[
            postal_frame[TREATMENT_GRID_COLUMN].between(
                lower, upper, inclusive="both"
            )
        ].copy()

        if decision_frame.empty:
            LOGGER.warning(
                "Postal code %s has no treatment-grid points in decision range "
                "[%s, %s].",
                postal_code,
                lower,
                upper,
            )
            average_return = maximum_return = minimum_return = np.nan
        else:
            average_return = float(decision_frame[MARGINAL_RETURN_COLUMN].mean())
            maximum_return = float(decision_frame[MARGINAL_RETURN_COLUMN].max())
            minimum_return = float(decision_frame[MARGINAL_RETURN_COLUMN].min())

        rows.append(
            {
                POSTAL_COLUMN: postal_code,
                group_column: str(regions[0]),
                "decision_range_start_mm": float(lower),
                "decision_range_end_mm": float(upper),
                "average_marginal_return_t_ac_per_mm": average_return,
                "maximum_marginal_return_t_ac_per_mm": maximum_return,
                "minimum_marginal_return_t_ac_per_mm": minimum_return,
                "n_treatment_grid_points_in_decision_range": int(
                    len(decision_frame)
                ),
                "minimum_available_treatment_mm": float(
                    postal_frame[TREATMENT_GRID_COLUMN].min()
                ),
                "maximum_available_treatment_mm": float(
                    postal_frame[TREATMENT_GRID_COLUMN].max()
                ),
            }
        )
    return pd.DataFrame(rows)


def build_risk_return_summary(
    exposure: pd.DataFrame,
    returns: pd.DataFrame,
    *,
    group_column: str,
) -> pd.DataFrame:
    result = exposure.merge(
        returns,
        on=[POSTAL_COLUMN, group_column],
        how="inner",
        validate="one_to_one",
    )
    observed_only = sorted(
        set(exposure[POSTAL_COLUMN]) - set(result[POSTAL_COLUMN])
    )
    curve_only = sorted(set(returns[POSTAL_COLUMN]) - set(result[POSTAL_COLUMN]))
    if observed_only:
        LOGGER.warning(
            "Postal codes present in observed data but absent from curves: %s",
            observed_only,
        )
    if curve_only:
        LOGGER.warning(
            "Postal codes present in curves but absent from observed data: %s",
            curve_only,
        )
    result = result.dropna(
        subset=[
            "exposure_frequency_pct",
            "average_marginal_return_t_ac_per_mm",
        ]
    ).copy()
    if result.empty:
        raise ValueError(
            "No postal codes had both valid exposure and marginal-return summaries."
        )
    ordered_regions = [
        region for region in REGION_ORDER if region in result[group_column].unique()
    ]
    extras = sorted(
        set(result[group_column].dropna().unique()) - set(ordered_regions)
    )
    categorical_order = ordered_regions + extras
    result[group_column] = pd.Categorical(
        result[group_column], categories=categorical_order, ordered=True
    )
    return result.sort_values([group_column, POSTAL_COLUMN]).reset_index(drop=True)


def safe_axis_limits(
    values: pd.Series,
    *,
    relative_padding: float,
    minimum_padding: float,
    lower_bound: float | None = None,
    upper_bound: float | None = None,
) -> tuple[float, float]:
    numeric = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if numeric.size == 0:
        raise ValueError("Cannot calculate axis limits from an empty series.")
    value_min = float(np.min(numeric))
    value_max = float(np.max(numeric))
    spread = value_max - value_min
    padding = max(spread * relative_padding, minimum_padding)
    lower = value_min - padding
    upper = value_max + padding
    if lower_bound is not None:
        lower = max(lower_bound, lower)
    if upper_bound is not None:
        upper = min(upper_bound, upper)
    if not lower < upper:
        lower = value_min - minimum_padding
        upper = value_max + minimum_padding
    return lower, upper


def plot_risk_return(
    summary: pd.DataFrame,
    *,
    settings: StageSettings,
    group_column: str,
    risk_threshold: float,
    return_threshold: float,
    dot_size: float,
    y_tick_interval: float,
    annotate_postal_codes: bool,
    output_path: Path,
    dpi: int,
) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 6.8))

    ax.axvline(
        risk_threshold,
        color="gray",
        linestyle="--",
        linewidth=1.1,
        alpha=0.8,
        zorder=1,
    )
    ax.axhline(
        return_threshold,
        color="gray",
        linestyle="--",
        linewidth=1.1,
        alpha=0.8,
        zorder=1,
    )

    regions_present = summary[group_column].dropna().astype(str).unique().tolist()
    region_order = [region for region in REGION_ORDER if region in regions_present]
    region_order.extend(
        sorted(region for region in regions_present if region not in region_order)
    )

    for region in region_order:
        region_frame = summary.loc[
            summary[group_column].astype(str) == region
        ].copy()
        if region_frame.empty:
            continue
        ax.scatter(
            region_frame["exposure_frequency_pct"],
            region_frame["average_marginal_return_t_ac_per_mm"],
            s=dot_size,
            color=REGION_COLORS.get(region, "gray"),
            marker=REGION_MARKERS.get(region, "o"),
            edgecolor="black",
            linewidth=1.1,
            alpha=0.92,
            label=REGION_DISPLAY_NAMES.get(region, region),
            zorder=3,
        )

    if annotate_postal_codes:
        x_span = float(
            summary["exposure_frequency_pct"].max()
            - summary["exposure_frequency_pct"].min()
        )
        x_offset = max(0.012 * x_span, 0.35)
        for _, row in summary.iterrows():
            ax.annotate(
                str(row[POSTAL_COLUMN]),
                xy=(
                    float(row["exposure_frequency_pct"]),
                    float(row["average_marginal_return_t_ac_per_mm"]),
                ),
                xytext=(x_offset, 0),
                textcoords="offset points",
                fontsize=8,
                va="center",
                alpha=0.88,
                zorder=4,
            )

    decision_start = min(settings.decision_start, settings.decision_end)
    decision_end = max(settings.decision_start, settings.decision_end)
    exposure_threshold = float(summary["exposure_threshold_mm"].iloc[0])

    ax.set_xlabel(
        f"Observed frequency of {settings.long_display.lower()} water "
        f"deficit/excess ≤ {exposure_threshold:g} mm (%)",
        fontsize=11.5,
    )
    ax.set_ylabel(
        f"Average marginal return from {decision_start:g} to {decision_end:g} mm\n"
        "(t/ac per mm)",
        fontsize=11.5,
    )
    ax.set_title(
        f"{settings.long_display} Postal-Level Risk × Return Decision Plot",
        fontsize=14,
    )

    x_limits = safe_axis_limits(
        summary["exposure_frequency_pct"],
        relative_padding=0.10,
        minimum_padding=2.0,
        lower_bound=0.0,
        upper_bound=100.0,
    )
    y_limits = safe_axis_limits(
        summary["average_marginal_return_t_ac_per_mm"],
        relative_padding=0.12,
        minimum_padding=0.003,
    )
    # Ensure reference lines remain visible even when outside the point range.
    x_limits = (
        min(x_limits[0], max(0.0, risk_threshold - 2.0)),
        max(x_limits[1], min(100.0, risk_threshold + 2.0)),
    )
    y_limits = (
        min(y_limits[0], return_threshold - 0.002),
        max(y_limits[1], return_threshold + 0.002),
    )
    ax.set_xlim(x_limits)
    ax.set_ylim(y_limits)

    if y_tick_interval <= 0:
        raise ValueError("--y-tick-interval must be greater than zero.")
    ax.yaxis.set_major_locator(MultipleLocator(y_tick_interval))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.tick_params(axis="both", labelsize=10)
    ax.grid(axis="both", linestyle="--", alpha=0.28, zorder=0)
    ax.legend(
        title="Region",
        frameon=True,
        loc="best",
        scatterpoints=1,
        markerscale=0.82,
    )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def write_report(
    path: Path,
    *,
    analysis: AnalysisSettings,
    input_paths: dict[str, Path],
    output_paths: OutputPaths,
    observed: pd.DataFrame,
    curves: pd.DataFrame,
    summary: pd.DataFrame,
    group_column: str,
) -> None:
    report = {
        "analysis": asdict(analysis),
        "inputs": {key: str(value) for key, value in input_paths.items()},
        "outputs": {
            "summary_csv": str(output_paths.summary_csv),
            "figure_png": str(output_paths.figure_png),
        },
        "sample": {
            "n_observed_rows_used": int(len(observed)),
            "n_curve_rows_used": int(len(curves)),
            "n_postal_codes_in_summary": int(summary[POSTAL_COLUMN].nunique()),
            "n_regions_in_summary": int(summary[group_column].nunique()),
            "postal_codes": sorted(summary[POSTAL_COLUMN].astype(str).unique().tolist()),
            "regions": sorted(summary[group_column].astype(str).unique().tolist()),
        },
        "summary_statistics": {
            "exposure_frequency_pct_min": float(
                summary["exposure_frequency_pct"].min()
            ),
            "exposure_frequency_pct_max": float(
                summary["exposure_frequency_pct"].max()
            ),
            "average_marginal_return_min": float(
                summary["average_marginal_return_t_ac_per_mm"].min()
            ),
            "average_marginal_return_max": float(
                summary["average_marginal_return_t_ac_per_mm"].max()
            ),
        },
        "software_method": {
            "exposure_definition": "percentage of observed postal-years with T <= threshold",
            "return_definition": (
                "arithmetic mean of exported marginal_return values at treatment-grid "
                "points within the inclusive decision range"
            ),
            "curve_source": "Savitzky-Golay-smoothed postal dose-response curves",
            "reference_lines": "user-configurable decision aids",
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    settings_default = STAGE_SETTINGS[args.stage]

    decision_start = (
        settings_default.decision_start
        if args.decision_start is None
        else float(args.decision_start)
    )
    decision_end = (
        settings_default.decision_end
        if args.decision_end is None
        else float(args.decision_end)
    )
    if not decision_start < decision_end:
        raise ValueError(
            "The decision range must satisfy decision-start < decision-end."
        )
    settings = StageSettings(
        stage=settings_default.stage,
        short_display=settings_default.short_display,
        long_display=settings_default.long_display,
        treatment=settings_default.treatment,
        decision_start=decision_start,
        decision_end=decision_end,
    )
    exposure_threshold = (
        settings.default_exposure_threshold
        if args.exposure_threshold is None
        else float(args.exposure_threshold)
    )

    observed_path, curve_path, group_path, output_paths = resolve_paths(
        args, args.stage
    )
    output_paths.output_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Stage: %s (%s)", settings.stage, settings.long_display)
    LOGGER.info("Observed data: %s", observed_path)
    LOGGER.info("Smoothed marginal-return data: %s", curve_path)
    LOGGER.info("Postal grouping: %s", group_path)

    grouping = load_grouping(
        group_path,
        group_column=args.group_column,
        group_postal_column=args.group_postal_column,
    )
    observed = load_observed_data(observed_path, settings.treatment)
    curves = load_curve_data(curve_path)

    observed = merge_region_assignments(
        observed,
        grouping,
        group_column=args.group_column,
        source_name="Observed dataset",
    )
    curves = merge_region_assignments(
        curves,
        grouping,
        group_column=args.group_column,
        source_name="Smoothed curve dataset",
    )

    exposure = calculate_exposure_summary(
        observed,
        treatment=settings.treatment,
        exposure_threshold=exposure_threshold,
        group_column=args.group_column,
    )
    returns = calculate_return_summary(
        curves,
        decision_start=settings.decision_start,
        decision_end=settings.decision_end,
        group_column=args.group_column,
    )
    summary = build_risk_return_summary(
        exposure,
        returns,
        group_column=args.group_column,
    )
    summary.to_csv(output_paths.summary_csv, index=False)

    plot_risk_return(
        summary,
        settings=settings,
        group_column=args.group_column,
        risk_threshold=float(args.risk_threshold),
        return_threshold=float(args.return_threshold),
        dot_size=float(args.dot_size),
        y_tick_interval=float(args.y_tick_interval),
        annotate_postal_codes=not args.no_postal_labels,
        output_path=output_paths.figure_png,
        dpi=int(args.dpi),
    )

    analysis_settings = AnalysisSettings(
        stage=settings.stage,
        treatment=settings.treatment,
        decision_start_mm=settings.decision_start,
        decision_end_mm=settings.decision_end,
        exposure_threshold_mm=exposure_threshold,
        risk_reference_pct=float(args.risk_threshold),
        return_reference=float(args.return_threshold),
        return_metric="mean marginal_return across inclusive decision-range grid points",
    )
    write_report(
        output_paths.report_json,
        analysis=analysis_settings,
        input_paths={
            "observed_dataset": observed_path,
            "smoothed_marginal_returns": curve_path,
            "postal_grouping": group_path,
        },
        output_paths=output_paths,
        observed=observed,
        curves=curves,
        summary=summary,
        group_column=args.group_column,
    )

    LOGGER.info("Saved postal summary: %s", output_paths.summary_csv)
    LOGGER.info("Saved risk-return figure: %s", output_paths.figure_png)
    LOGGER.info("Saved reproducibility report: %s", output_paths.report_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
