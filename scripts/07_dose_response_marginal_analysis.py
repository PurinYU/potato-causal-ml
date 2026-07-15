#!/usr/bin/env python3
"""
dose_response_marginal_analysis.py
==================================


The script combines three original workflow steps:

1. Smooth each postal-code dose-response curve with a Savitzky-Golay filter.
2. Estimate postal-code marginal yield return from the smoothed curve.
3. Produce:
   - one smoothed dose-response figure for every postal code;
   - one combined figure containing all postal-code curves;
   - regionally aggregated smoothed dose-response curves; and
   - a regional marginal-return heatmap.

The seasonal setting controls the treatment label, input filename, output names,
plot display range, and x-axis ticks. The expected observed-curve input is the
file exported by ``s_learner_rf_estimation.py``:

    outputs/s_learner_rf/{STAGE}/{STAGE}_rf_postal_dose_response_curves.csv

Expected curve columns
----------------------
Required:
    PostalCode     Postal-code identifier.
    t              Counterfactual treatment-grid value in mm.
    yhat           Predicted yield at the treatment-grid value.

Optional but used when available:
    lwr, upr        Approximate lower and upper residual-band limits.
    supported_flag  Whether the grid value lies within descriptive postal-level
                    treatment support.
    postal_t_support_low, postal_t_support_high
    n_postal_training_observations

Expected postal grouping columns
--------------------------------
    Group           Internal region label, e.g. Region A.
    Postal Code     Postal-code identifier. ``PostalCode`` is also accepted.

Default grouping file:
    data_path/postal_grouped.csv

Examples
--------
    python dose_response_marginal_analysis.py --stage MS

    python dose_response_marginal_analysis.py \
        --stage SS \
        --group-path data_path/postal_grouped.csv

Outputs
-------
Under ``outputs/dose_response_analysis/{STAGE}/``:

    {STAGE}_postal_smoothed_marginal_returns.csv
    {STAGE}_postal_marginal_return_summary.csv
    {STAGE}_smoothed_postal_curves.png
    individual_postal_curves/{STAGE}_smoothed_curve_<PostalCode>.png
    {STAGE}_regional_smoothed_curves_marginal_returns.csv
    {STAGE}_regional_dose_response_and_marginal_return_heatmap.png
    {STAGE}_dose_response_analysis_summary.json

Notes
-----
* Marginal return is estimated as the numerical derivative of the smoothed
  curve, dY/dT, and is reported in t/ac per mm.
* The regional curve is the arithmetic mean of the smoothed postal-code curves
  assigned to each region. Regional marginal return is then calculated as the
  derivative of that aggregated regional curve.
* The requested stage-specific display ranges affect figures only. CSV outputs
  retain the complete treatment grid exported by the S-learner.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import MaxNLocator
from scipy.signal import savgol_filter


LOGGER = logging.getLogger("dose_response_marginal_analysis")
VALID_STAGES = ("SS", "MS", "LS")


@dataclass(frozen=True)
class StageSettings:
    stage: str
    short_display: str
    long_display: str
    treatment: str
    x_label: str
    display_range: tuple[float, float]
    x_ticks: np.ndarray


STAGE_SETTINGS: dict[str, StageSettings] = {
    "SS": StageSettings(
        stage="SS",
        short_display="ES",
        long_display="Early-season",
        treatment="SS Water Def Excess",
        x_label="Early-season Water Deficit/Excess (mm)",
        display_range=(-80.0, 100.0),
        x_ticks=np.arange(-80, 101, 30),
    ),
    "MS": StageSettings(
        stage="MS",
        short_display="MS",
        long_display="Mid-season",
        treatment="MS Water Def Excess",
        x_label="Mid-season Water Deficit/Excess (mm)",
        display_range=(-170.0, 80.0),
        x_ticks=np.arange(-170, 81, 20),
    ),
    "LS": StageSettings(
        stage="LS",
        short_display="LS",
        long_display="Late-season",
        treatment="LS Water Def Excess",
        x_label="Late-season Water Deficit/Excess (mm)",
        display_range=(-60.0, 140.0),
        x_ticks=np.arange(-60, 141, 25),
    ),
}


DEFAULT_REGION_ORDER = ["Region A", "Region B", "Region C", "Region D"]
DEFAULT_REGION_DISPLAY_NAMES = {
    "Region A": "NW",
    "Region B": "CW",
    "Region C": "CE",
    "Region D": "Region East",
}
DEFAULT_REGION_COLORS = {
    "Region A": "#E69F00",
    "Region B": "#56B4E9",
    "Region C": "#009E73",
    "Region D": "#CC79A7",
}
DEFAULT_REGION_LINESTYLES = {
    "Region A": "-",
    "Region B": "--",
    "Region C": "-.",
    "Region D": ":",
}
DEFAULT_REGION_MARKERS = {
    "Region A": "o",
    "Region B": "s",
    "Region C": "^",
    "Region D": "D",
}


@dataclass(frozen=True)
class OutputPaths:
    output_dir: Path
    individual_dir: Path
    detail_csv: Path
    postal_summary_csv: Path
    postal_curves_png: Path
    regional_csv: Path
    regional_figure_png: Path
    summary_json: Path


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Smooth Random Forest S-learner dose-response curves, estimate "
            "marginal returns, and generate postal and regional figures."
        )
    )
    parser.add_argument(
        "--stage",
        choices=VALID_STAGES,
        default="MS",
        help="Seasonal treatment stage. Default: MS.",
    )
    parser.add_argument(
        "--curves-path",
        type=Path,
        default=None,
        help=(
            "Observed postal-curve CSV. Default: "
            "outputs/s_learner_rf/{STAGE}/{STAGE}_rf_postal_dose_response_curves.csv"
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
        help="Output directory. Default: outputs/dose_response_analysis/{STAGE}.",
    )
    parser.add_argument(
        "--postal-column",
        default="PostalCode",
        help="Postal-code column in the curve file. Default: PostalCode.",
    )
    parser.add_argument(
        "--group-column",
        default="Group",
        help="Region column in the grouping file. Default: Group.",
    )
    parser.add_argument(
        "--group-postal-column",
        default=None,
        help=(
            "Postal-code column in the grouping file. When omitted, the script "
            "accepts either 'Postal Code' or 'PostalCode'."
        ),
    )
    parser.add_argument(
        "--preferred-window",
        type=int,
        default=9,
        help="Preferred odd Savitzky-Golay window length. Default: 9.",
    )
    parser.add_argument(
        "--polyorder",
        type=int,
        default=3,
        help="Savitzky-Golay polynomial order. Default: 3.",
    )
    parser.add_argument(
        "--color-limit",
        type=float,
        default=0.04,
        help="Symmetric regional heatmap limit in t/ac per mm. Default: 0.04.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Saved figure resolution. Default: 300 dpi.",
    )
    parser.add_argument(
        "--use-region-markers",
        action="store_true",
        help="Add distinct markers to regional curves for grayscale accessibility.",
    )
    parser.add_argument(
        "--interpret-all-points",
        action="store_true",
        help=(
            "Calculate postal summary extrema over the complete grid. By default, "
            "supported points are used when supported_flag is available."
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable detailed logging.",
    )
    return parser.parse_args(argv)


def resolve_paths(args: argparse.Namespace, stage: str) -> tuple[Path, Path, OutputPaths]:
    curves_path = args.curves_path or Path(
        f"outputs/s_learner_rf/{stage}/{stage}_rf_postal_dose_response_curves.csv"
    )
    output_dir = args.output_dir or Path(f"outputs/dose_response_analysis/{stage}")
    individual_dir = output_dir / "individual_postal_curves"
    paths = OutputPaths(
        output_dir=output_dir,
        individual_dir=individual_dir,
        detail_csv=output_dir / f"{stage}_postal_smoothed_marginal_returns.csv",
        postal_summary_csv=output_dir / f"{stage}_postal_marginal_return_summary.csv",
        postal_curves_png=output_dir / f"{stage}_smoothed_postal_curves.png",
        regional_csv=output_dir / f"{stage}_regional_smoothed_curves_marginal_returns.csv",
        regional_figure_png=(
            output_dir
            / f"{stage}_regional_dose_response_and_marginal_return_heatmap.png"
        ),
        summary_json=output_dir / f"{stage}_dose_response_analysis_summary.json",
    )
    return Path(curves_path), Path(args.group_path), paths


def standardize_postal_code(values: pd.Series) -> pd.Series:
    """Uppercase postal codes and remove all internal whitespace."""
    return (
        values.astype("string")
        .str.upper()
        .str.replace(r"\s+", "", regex=True)
        .str.strip()
    )


def parse_bool_series(values: pd.Series) -> pd.Series:
    """Convert common CSV boolean representations to a strict Boolean series."""
    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False).astype(bool)
    normalized = values.astype("string").str.strip().str.lower()
    mapping = {
        "true": True,
        "1": True,
        "yes": True,
        "y": True,
        "false": False,
        "0": False,
        "no": False,
        "n": False,
    }
    unknown = sorted(normalized.dropna().loc[~normalized.isin(mapping)].unique().tolist())
    if unknown:
        raise ValueError(f"Unrecognized supported_flag values: {unknown}")
    return normalized.map(mapping).fillna(False).astype(bool)


def choose_odd_window(n_points: int, preferred: int, polyorder: int) -> int:
    """Choose the largest valid odd Savitzky-Golay window not exceeding n_points."""
    if polyorder < 0:
        raise ValueError("polyorder must be non-negative.")
    if preferred <= 0:
        raise ValueError("preferred-window must be positive.")
    if n_points <= polyorder:
        raise ValueError(
            f"A curve with {n_points} points cannot use polyorder={polyorder}."
        )

    candidate = min(preferred, n_points)
    if candidate % 2 == 0:
        candidate -= 1

    minimum = polyorder + 1
    if minimum % 2 == 0:
        minimum += 1

    if candidate < minimum:
        candidate = minimum
    if candidate > n_points:
        candidate = n_points if n_points % 2 == 1 else n_points - 1
    if candidate <= polyorder or candidate < 3:
        raise ValueError(
            f"Could not choose a valid smoothing window for n={n_points}, "
            f"preferred={preferred}, and polyorder={polyorder}."
        )
    return int(candidate)


def first_zero_crossing(x: np.ndarray, y: np.ndarray) -> float:
    """Return the first zero crossing of y(x), using linear interpolation."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    for index in range(len(y) - 1):
        y1, y2 = y[index], y[index + 1]
        if not np.isfinite(y1) or not np.isfinite(y2):
            continue
        if np.isclose(y1, 0.0):
            return float(x[index])
        if y1 * y2 < 0:
            crossing = x[index] - y1 * (x[index + 1] - x[index]) / (y2 - y1)
            return float(crossing)
    return float("nan")


def validate_equal_spacing(treatment_grid: np.ndarray, postal_code: str) -> None:
    """Warn when the grid is not approximately equally spaced."""
    if len(treatment_grid) < 3:
        return
    differences = np.diff(treatment_grid)
    if np.any(differences <= 0):
        raise ValueError(f"Treatment grid is not strictly increasing for {postal_code}.")
    if not np.allclose(differences, differences[0], rtol=1e-5, atol=1e-8):
        LOGGER.warning(
            "Treatment grid for %s is not equally spaced. The Savitzky-Golay "
            "filter is being applied by grid index, while derivatives use the "
            "actual treatment values.",
            postal_code,
        )


def load_curves(path: Path, postal_column: str) -> pd.DataFrame:
    """Load and validate the observed postal dose-response curve export."""
    if not path.exists():
        raise FileNotFoundError(
            f"Curve file not found: {path}\n"
            "Run s_learner_rf_estimation.py first or pass --curves-path."
        )
    frame = pd.read_csv(path)
    frame.columns = [str(column).strip() for column in frame.columns]
    required = {postal_column, "t", "yhat"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Curve file is missing required columns: {missing}")

    frame[postal_column] = standardize_postal_code(frame[postal_column])
    frame["t"] = pd.to_numeric(frame["t"], errors="coerce")
    frame["yhat"] = pd.to_numeric(frame["yhat"], errors="coerce")
    for column in ("lwr", "upr", "postal_t_support_low", "postal_t_support_high"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if "supported_flag" in frame.columns:
        frame["supported_flag"] = parse_bool_series(frame["supported_flag"])
    else:
        frame["supported_flag"] = True
        LOGGER.warning(
            "The curve file has no supported_flag column; all treatment-grid "
            "values will be treated as supported."
        )

    before = len(frame)
    frame = frame.dropna(subset=[postal_column, "t", "yhat"]).copy()
    if len(frame) < before:
        LOGGER.warning("Dropped %d curve rows with missing key values.", before - len(frame))

    duplicated = frame.duplicated([postal_column, "t"], keep=False)
    if duplicated.any():
        examples = frame.loc[duplicated, [postal_column, "t"]].head().to_dict("records")
        raise ValueError(
            "The curve file contains duplicate PostalCode x t rows. "
            f"Examples: {examples}"
        )

    frame = frame.sort_values([postal_column, "t"]).reset_index(drop=True)
    if frame.empty:
        raise ValueError("The curve file contains no usable rows.")
    return frame


def smooth_postal_curves(
    curves: pd.DataFrame,
    *,
    postal_column: str,
    preferred_window: int,
    polyorder: int,
    interpret_only_supported: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Smooth postal curves and derive first- and second-order responses."""
    detailed_frames: list[pd.DataFrame] = []
    summary_rows: list[dict[str, Any]] = []

    for postal_code, postal_frame in curves.groupby(postal_column, sort=True):
        postal_frame = postal_frame.sort_values("t").reset_index(drop=True).copy()
        t_values = postal_frame["t"].to_numpy(dtype=float)
        validate_equal_spacing(t_values, str(postal_code))
        window = choose_odd_window(len(postal_frame), preferred_window, polyorder)

        postal_frame["yhat_sg"] = savgol_filter(
            postal_frame["yhat"].to_numpy(dtype=float),
            window_length=window,
            polyorder=polyorder,
            mode="interp",
        )
        for source, target in (("lwr", "lwr_sg"), ("upr", "upr_sg")):
            if source in postal_frame.columns and postal_frame[source].notna().all():
                postal_frame[target] = savgol_filter(
                    postal_frame[source].to_numpy(dtype=float),
                    window_length=window,
                    polyorder=polyorder,
                    mode="interp",
                )

        postal_frame["marginal_return"] = np.gradient(
            postal_frame["yhat_sg"].to_numpy(dtype=float), t_values
        )
        postal_frame["second_derivative"] = np.gradient(
            postal_frame["marginal_return"].to_numpy(dtype=float), t_values
        )
        postal_frame["savgol_window_length"] = window
        postal_frame["savgol_polyorder"] = polyorder
        postal_frame["yhat_sg_supported"] = postal_frame["yhat_sg"].where(
            postal_frame["supported_flag"]
        )
        postal_frame["marginal_return_supported"] = postal_frame[
            "marginal_return"
        ].where(postal_frame["supported_flag"])

        interpretation = (
            postal_frame.loc[postal_frame["supported_flag"]].copy()
            if interpret_only_supported
            else postal_frame.copy()
        )
        if interpretation.empty:
            LOGGER.warning(
                "Postal code %s has no supported grid points; summary metrics are NA.",
                postal_code,
            )
            summary_rows.append(
                {
                    postal_column: postal_code,
                    "n_grid_points": int(len(postal_frame)),
                    "n_supported_points": 0,
                    "savgol_window_length": window,
                    "savgol_polyorder": polyorder,
                    "interpretation_domain": "supported_points",
                    "t_at_max_marginal_return": np.nan,
                    "max_marginal_return": np.nan,
                    "t_at_min_marginal_return": np.nan,
                    "min_marginal_return": np.nan,
                    "first_zero_crossing_marginal_return": np.nan,
                    "response_span": np.nan,
                }
            )
        else:
            maximum_index = interpretation["marginal_return"].idxmax()
            minimum_index = interpretation["marginal_return"].idxmin()
            summary_rows.append(
                {
                    postal_column: postal_code,
                    "n_grid_points": int(len(postal_frame)),
                    "n_supported_points": int(postal_frame["supported_flag"].sum()),
                    "savgol_window_length": window,
                    "savgol_polyorder": polyorder,
                    "interpretation_domain": (
                        "supported_points" if interpret_only_supported else "complete_grid"
                    ),
                    "t_at_max_marginal_return": float(
                        postal_frame.loc[maximum_index, "t"]
                    ),
                    "max_marginal_return": float(
                        postal_frame.loc[maximum_index, "marginal_return"]
                    ),
                    "t_at_min_marginal_return": float(
                        postal_frame.loc[minimum_index, "t"]
                    ),
                    "min_marginal_return": float(
                        postal_frame.loc[minimum_index, "marginal_return"]
                    ),
                    "first_zero_crossing_marginal_return": first_zero_crossing(
                        interpretation["t"].to_numpy(dtype=float),
                        interpretation["marginal_return"].to_numpy(dtype=float),
                    ),
                    "response_span": float(
                        interpretation["yhat_sg"].max()
                        - interpretation["yhat_sg"].min()
                    ),
                }
            )

        detailed_frames.append(postal_frame)

    return (
        pd.concat(detailed_frames, ignore_index=True),
        pd.DataFrame(summary_rows),
    )


def displayed_subset(frame: pd.DataFrame, settings: StageSettings) -> pd.DataFrame:
    """Restrict data to the requested figure range without altering saved CSVs."""
    lower, upper = settings.display_range
    subset = frame.loc[frame["t"].between(lower, upper, inclusive="both")].copy()
    if subset.empty:
        raise ValueError(
            f"No treatment-grid values fall inside the {settings.stage} display range "
            f"{settings.display_range}."
        )
    return subset


def shade_unsupported_domain(
    ax: plt.Axes,
    postal_frame: pd.DataFrame,
    settings: StageSettings,
) -> None:
    """Shade portions of the displayed axis outside descriptive postal support."""
    lower_display, upper_display = settings.display_range
    supported = postal_frame.loc[postal_frame["supported_flag"], "t"]
    if supported.empty:
        ax.axvspan(lower_display, upper_display, color="black", alpha=0.05, zorder=0)
        return
    support_lower = max(lower_display, float(supported.min()))
    support_upper = min(upper_display, float(supported.max()))
    if lower_display < support_lower:
        ax.axvspan(lower_display, support_lower, color="black", alpha=0.05, zorder=0)
    if support_upper < upper_display:
        ax.axvspan(support_upper, upper_display, color="black", alpha=0.05, zorder=0)


def calculate_y_limits(frame: pd.DataFrame, columns: Iterable[str]) -> tuple[float, float]:
    """Calculate robust plot limits from available prediction columns."""
    arrays: list[np.ndarray] = []
    for column in columns:
        if column in frame.columns:
            values = pd.to_numeric(frame[column], errors="coerce").dropna().to_numpy()
            if values.size:
                arrays.append(values.astype(float))
    if not arrays:
        raise ValueError("No finite prediction values were available for y-axis limits.")
    values = np.concatenate(arrays)
    lower, upper = np.percentile(values, [1, 99])
    padding = max(0.25, 0.06 * max(upper - lower, 1e-8))
    return float(lower - padding), float(upper + padding)


def plot_individual_postal_curves(
    detail: pd.DataFrame,
    *,
    settings: StageSettings,
    postal_column: str,
    output_dir: Path,
    dpi: int,
) -> list[Path]:
    """Save one smoothed dose-response figure per postal code."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for postal_code, postal_frame in detail.groupby(postal_column, sort=True):
        plot_frame = displayed_subset(postal_frame, settings).sort_values("t")
        y_columns = ["yhat_sg"]
        if "lwr_sg" in plot_frame.columns and "upr_sg" in plot_frame.columns:
            y_columns.extend(["lwr_sg", "upr_sg"])
        y_limits = calculate_y_limits(plot_frame, y_columns)

        fig, ax = plt.subplots(figsize=(7.8, 5.4))
        shade_unsupported_domain(ax, plot_frame, settings)
        ax.plot(
            plot_frame["t"],
            plot_frame["yhat_sg"],
            linewidth=2.2,
            label="Smoothed dose-response curve",
        )
        if "lwr_sg" in plot_frame.columns and "upr_sg" in plot_frame.columns:
            ax.fill_between(
                plot_frame["t"],
                plot_frame["lwr_sg"],
                plot_frame["upr_sg"],
                alpha=0.16,
                linewidth=0,
                label="Approximate residual band",
            )

        ax.axvline(0, color="black", linestyle="--", linewidth=1.0, alpha=0.75)
        ax.set_xlim(settings.display_range)
        ax.set_xticks(settings.x_ticks)
        ax.set_ylim(y_limits)
        ax.set_xlabel(settings.x_label)
        ax.set_ylabel("Predicted Yield (t/ac)")
        ax.set_title(
            f"{settings.long_display} Smoothed Dose–Response Curve — {postal_code}"
        )
        ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
        ax.grid(which="major", linestyle="--", alpha=0.35)
        ax.legend(frameon=True, fontsize=9)
        fig.tight_layout()

        path = output_dir / f"{settings.stage}_smoothed_curve_{postal_code}.png"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        written.append(path)
    return written


def plot_all_postal_curves(
    detail: pd.DataFrame,
    *,
    settings: StageSettings,
    postal_column: str,
    output_path: Path,
    dpi: int,
) -> None:
    """Plot every postal-code smoothed curve on a common stage-specific axis."""
    plot_frame = displayed_subset(detail, settings)
    y_limits = calculate_y_limits(plot_frame, ["yhat_sg"])
    postal_codes = sorted(plot_frame[postal_column].dropna().unique().tolist())

    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    for postal_code in postal_codes:
        postal_frame = plot_frame.loc[plot_frame[postal_column] == postal_code].sort_values("t")
        ax.plot(
            postal_frame["t"],
            postal_frame["yhat_sg"],
            linewidth=1.5,
            alpha=0.88,
            label=str(postal_code),
        )

    ax.axvline(0, color="black", linestyle="--", linewidth=1.0, alpha=0.75)
    ax.set_xlim(settings.display_range)
    ax.set_xticks(settings.x_ticks)
    ax.set_ylim(y_limits)
    ax.set_xlabel(settings.x_label)
    ax.set_ylabel("Predicted Yield (t/ac)")
    ax.set_title(f"Smoothed Postal-Code Dose–Response Curves ({settings.short_display})")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.grid(which="major", linestyle="--", alpha=0.35)
    ax.legend(
        title="Postal code",
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        fontsize=8,
        ncol=1,
        frameon=True,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def detect_group_postal_column(
    grouping: pd.DataFrame, explicitly_requested: str | None
) -> str:
    """Resolve the postal-code column in the grouping table."""
    if explicitly_requested:
        if explicitly_requested not in grouping.columns:
            raise ValueError(
                f"Grouping file does not contain --group-postal-column "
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
) -> tuple[pd.DataFrame, str]:
    """Load and validate postal-to-region assignments."""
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
    postal_column = detect_group_postal_column(grouping, group_postal_column)
    grouping["PostalCode_std"] = standardize_postal_code(grouping[postal_column])
    grouping[group_column] = grouping[group_column].astype("string").str.strip()
    grouping = grouping.dropna(subset=["PostalCode_std", group_column]).copy()

    duplicated = grouping.duplicated("PostalCode_std", keep=False)
    if duplicated.any():
        duplicate_rows = grouping.loc[
            duplicated, ["PostalCode_std", group_column]
        ].sort_values("PostalCode_std")
        conflicting = duplicate_rows.groupby("PostalCode_std")[group_column].nunique()
        conflicting = conflicting.loc[conflicting > 1]
        if not conflicting.empty:
            raise ValueError(
                "Some postal codes are assigned to multiple regions: "
                f"{conflicting.index.tolist()}"
            )
        grouping = grouping.drop_duplicates("PostalCode_std")
    return grouping, postal_column


def aggregate_regional_curves(
    detail: pd.DataFrame,
    grouping: pd.DataFrame,
    *,
    postal_column: str,
    group_column: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Average smoothed postal curves by region and differentiate the mean curve."""
    curve_frame = detail.copy()
    curve_frame["PostalCode_std"] = standardize_postal_code(curve_frame[postal_column])
    merged = curve_frame.merge(
        grouping[["PostalCode_std", group_column]],
        on="PostalCode_std",
        how="left",
        validate="many_to_one",
    )
    unmatched = sorted(
        merged.loc[merged[group_column].isna(), "PostalCode_std"]
        .dropna()
        .unique()
        .tolist()
    )
    if unmatched:
        LOGGER.warning(
            "Postal codes without a regional assignment will be excluded: %s",
            unmatched,
        )
    merged = merged.dropna(subset=[group_column, "t", "yhat_sg"]).copy()
    if merged.empty:
        raise ValueError("No postal curves remained after merging regional assignments.")

    regional = (
        merged.groupby([group_column, "t"], as_index=False)
        .agg(
            regional_yhat_sg=("yhat_sg", "mean"),
            n_postal_codes=("PostalCode_std", "nunique"),
        )
        .sort_values([group_column, "t"])
        .reset_index(drop=True)
    )

    result_frames: list[pd.DataFrame] = []
    for region, region_frame in regional.groupby(group_column, sort=False):
        region_frame = region_frame.sort_values("t").copy()
        if len(region_frame) < 2:
            LOGGER.warning("Region %s has fewer than two treatment-grid values.", region)
            region_frame["regional_marginal_return"] = np.nan
        else:
            region_frame["regional_marginal_return"] = np.gradient(
                region_frame["regional_yhat_sg"].to_numpy(dtype=float),
                region_frame["t"].to_numpy(dtype=float),
            )
        region_frame["Region_Display"] = region_frame[group_column].map(
            DEFAULT_REGION_DISPLAY_NAMES
        ).fillna(region_frame[group_column])
        result_frames.append(region_frame)

    result = pd.concat(result_frames, ignore_index=True)
    present_regions = result[group_column].dropna().unique().tolist()
    ordered_regions = [r for r in DEFAULT_REGION_ORDER if r in present_regions]
    ordered_regions.extend(sorted(set(present_regions) - set(ordered_regions)))
    return result, ordered_regions


def make_edges(values: np.ndarray) -> np.ndarray:
    """Convert sorted grid centers to pcolormesh cell edges."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        raise ValueError("Cannot create heatmap edges from an empty treatment grid.")
    if values.size == 1:
        return np.array([values[0] - 0.5, values[0] + 0.5])
    midpoints = (values[:-1] + values[1:]) / 2.0
    first_edge = values[0] - (midpoints[0] - values[0])
    last_edge = values[-1] + (values[-1] - midpoints[-1])
    return np.concatenate([[first_edge], midpoints, [last_edge]])


def regional_colormap() -> LinearSegmentedColormap:
    """Create a diverging marginal-return palette centered on zero."""
    cmap = LinearSegmentedColormap.from_list(
        "blue_white_red_wide_zero",
        [
            (0.00, "#2166AC"),
            (0.35, "#D1E5F0"),
            (0.46, "#FFFFFF"),
            (0.50, "#FFFFFF"),
            (0.54, "#FFFFFF"),
            (0.65, "#FDDBC7"),
            (1.00, "#B2182B"),
        ],
    )
    cmap.set_under("#053061")
    cmap.set_over("#67001F")
    return cmap


def plot_regional_curves_and_heatmap(
    regional: pd.DataFrame,
    *,
    settings: StageSettings,
    group_column: str,
    region_order: Sequence[str],
    output_path: Path,
    color_limit: float,
    dpi: int,
    use_markers: bool,
) -> None:
    """Create the combined regional smoothed-curve and marginal-return figure."""
    if color_limit <= 0:
        raise ValueError("color-limit must be positive.")
    display = displayed_subset(regional, settings)

    heatmap = display.pivot(
        index=group_column,
        columns="t",
        values="regional_marginal_return",
    )
    heatmap_regions = [region for region in region_order if region in heatmap.index]
    if not heatmap_regions:
        raise ValueError("No regions were available for the marginal-return heatmap.")
    plot_region_order = heatmap_regions[::-1]
    heatmap = heatmap.reindex(plot_region_order)
    heatmap = heatmap.reindex(sorted(heatmap.columns), axis=1)

    treatment_values = heatmap.columns.to_numpy(dtype=float)
    heatmap_matrix = heatmap.to_numpy(dtype=float)
    x_edges = make_edges(treatment_values)
    y_edges = np.arange(len(plot_region_order) + 1) - 0.5
    y_labels = [DEFAULT_REGION_DISPLAY_NAMES.get(r, r) for r in plot_region_order]

    figure = plt.figure(figsize=(10.2, 6.8))
    grid = figure.add_gridspec(
        nrows=2,
        ncols=2,
        width_ratios=[1.0, 0.045],
        height_ratios=[1.45, 0.72],
        hspace=0.16,
        wspace=0.08,
    )
    curve_ax = figure.add_subplot(grid[0, 0])
    heatmap_ax = figure.add_subplot(grid[1, 0], sharex=curve_ax)
    colorbar_ax = figure.add_subplot(grid[1, 1])

    for region in region_order:
        region_frame = display.loc[display[group_column] == region].sort_values("t")
        if region_frame.empty:
            continue
        kwargs: dict[str, Any] = {
            "label": DEFAULT_REGION_DISPLAY_NAMES.get(region, region),
            "color": DEFAULT_REGION_COLORS.get(region),
            "linestyle": DEFAULT_REGION_LINESTYLES.get(region, "-"),
            "linewidth": 2.4,
        }
        if use_markers:
            kwargs.update(
                {
                    "marker": DEFAULT_REGION_MARKERS.get(region, "o"),
                    "markersize": 4.2,
                    "markevery": max(1, len(region_frame) // 8),
                    "markerfacecolor": "white",
                    "markeredgewidth": 1.0,
                }
            )
        curve_ax.plot(
            region_frame["t"],
            region_frame["regional_yhat_sg"],
            **kwargs,
        )

    curve_ax.axvline(0, color="black", linestyle="--", linewidth=1.0, alpha=0.8)
    curve_ax.set_xlim(settings.display_range)
    curve_ax.set_xticks(settings.x_ticks)
    curve_ax.set_ylabel("Predicted Yield (t/ac)", fontsize=12)
    curve_ax.set_title(
        f"A. Regional Aggregated Smoothed Dose–Response Curves "
        f"({settings.short_display})",
        fontsize=14,
        loc="left",
    )
    curve_ax.grid(axis="both", linestyle="--", alpha=0.35)
    curve_ax.legend(title="Region", frameon=True, loc="best", handlelength=3.2)
    curve_ax.tick_params(axis="x", labelbottom=False)

    norm = TwoSlopeNorm(vmin=-color_limit, vcenter=0.0, vmax=color_limit)
    mesh = heatmap_ax.pcolormesh(
        x_edges,
        y_edges,
        heatmap_matrix,
        cmap=regional_colormap(),
        norm=norm,
        shading="auto",
    )
    heatmap_ax.axvline(0, color="black", linestyle="--", linewidth=1.0, alpha=0.8)
    heatmap_ax.set_yticks(np.arange(len(plot_region_order)))
    heatmap_ax.set_yticklabels(y_labels)
    heatmap_ax.set_ylim(-0.35, len(plot_region_order) - 0.65)
    heatmap_ax.set_xlim(settings.display_range)
    heatmap_ax.set_xticks(settings.x_ticks)
    heatmap_ax.set_xlabel(settings.x_label, fontsize=12)
    heatmap_ax.set_ylabel("Region", fontsize=12)
    heatmap_ax.set_title(
        f"B. Regional Marginal-Return Heatmap ({settings.short_display})",
        fontsize=14,
        loc="left",
    )

    colorbar = figure.colorbar(mesh, cax=colorbar_ax, extend="both")
    colorbar.set_label("Marginal Return (t/ac per mm)", fontsize=11)
    colorbar_ticks = np.linspace(-color_limit, color_limit, 5)
    colorbar.set_ticks(colorbar_ticks)
    colorbar.set_ticklabels([f"{value:.2f}" for value in colorbar_ticks])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def package_version(package_name: str) -> str | None:
    try:
        from importlib.metadata import PackageNotFoundError, version

        return version(package_name)
    except PackageNotFoundError:
        return None


def write_json(path: Path, payload: dict[str, Any]) -> None:
    def convert(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, tuple):
            return list(value)
        if isinstance(value, dict):
            return {str(key): convert(item) for key, item in value.items()}
        if isinstance(value, list):
            return [convert(item) for item in value]
        return value

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(convert(payload), handle, indent=2, ensure_ascii=False)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    stage = args.stage.upper()
    settings = STAGE_SETTINGS[stage]
    curves_path, group_path, output_paths = resolve_paths(args, stage)
    output_paths.output_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Stage: %s (%s)", stage, settings.long_display)
    LOGGER.info("Curve input: %s", curves_path)
    LOGGER.info("Grouping input: %s", group_path)
    LOGGER.info("Output directory: %s", output_paths.output_dir)

    curves = load_curves(curves_path, args.postal_column)
    detail, postal_summary = smooth_postal_curves(
        curves,
        postal_column=args.postal_column,
        preferred_window=args.preferred_window,
        polyorder=args.polyorder,
        interpret_only_supported=not args.interpret_all_points,
    )
    detail.to_csv(output_paths.detail_csv, index=False)
    postal_summary.to_csv(output_paths.postal_summary_csv, index=False)

    individual_paths = plot_individual_postal_curves(
        detail,
        settings=settings,
        postal_column=args.postal_column,
        output_dir=output_paths.individual_dir,
        dpi=args.dpi,
    )
    plot_all_postal_curves(
        detail,
        settings=settings,
        postal_column=args.postal_column,
        output_path=output_paths.postal_curves_png,
        dpi=args.dpi,
    )

    grouping, resolved_group_postal_column = load_grouping(
        group_path,
        group_column=args.group_column,
        group_postal_column=args.group_postal_column,
    )
    regional, region_order = aggregate_regional_curves(
        detail,
        grouping,
        postal_column=args.postal_column,
        group_column=args.group_column,
    )
    regional.to_csv(output_paths.regional_csv, index=False)
    plot_regional_curves_and_heatmap(
        regional,
        settings=settings,
        group_column=args.group_column,
        region_order=region_order,
        output_path=output_paths.regional_figure_png,
        color_limit=args.color_limit,
        dpi=args.dpi,
        use_markers=args.use_region_markers,
    )

    summary = {
        "script": Path(__file__).name,
        "script_version": "1.0.0",
        "stage": stage,
        "stage_display": settings.short_display,
        "stage_long_display": settings.long_display,
        "treatment": settings.treatment,
        "input_curves": curves_path,
        "input_grouping": group_path,
        "postal_column": args.postal_column,
        "group_column": args.group_column,
        "group_postal_column": resolved_group_postal_column,
        "n_curve_rows": int(len(curves)),
        "n_postal_codes": int(detail[args.postal_column].nunique()),
        "n_individual_figures": int(len(individual_paths)),
        "n_regions": int(regional[args.group_column].nunique()),
        "regions": region_order,
        "region_display_names": {
            region: DEFAULT_REGION_DISPLAY_NAMES.get(region, region)
            for region in region_order
        },
        "savgol": {
            "preferred_window_length": args.preferred_window,
            "polyorder": args.polyorder,
            "actual_window_lengths": sorted(
                detail["savgol_window_length"].dropna().astype(int).unique().tolist()
            ),
        },
        "marginal_return_method": "numpy.gradient of Savitzky-Golay-smoothed curve",
        "regional_curve_method": "mean of postal yhat_sg at each treatment-grid value",
        "regional_marginal_return_method": (
            "numpy.gradient of the aggregated regional smoothed curve"
        ),
        "display_range": settings.display_range,
        "x_ticks": settings.x_ticks,
        "heatmap_color_limit": args.color_limit,
        "interpretation_domain": (
            "complete_grid" if args.interpret_all_points else "supported_points_when_available"
        ),
        "outputs": {
            "postal_detail": output_paths.detail_csv,
            "postal_summary": output_paths.postal_summary_csv,
            "combined_postal_figure": output_paths.postal_curves_png,
            "individual_postal_figure_directory": output_paths.individual_dir,
            "regional_results": output_paths.regional_csv,
            "regional_figure": output_paths.regional_figure_png,
        },
        "package_versions": {
            "python": sys.version.split()[0],
            "numpy": package_version("numpy"),
            "pandas": package_version("pandas"),
            "matplotlib": package_version("matplotlib"),
            "scipy": package_version("scipy"),
        },
    }
    write_json(output_paths.summary_json, summary)

    LOGGER.info("Saved postal smoothing and marginal returns: %s", output_paths.detail_csv)
    LOGGER.info("Saved postal summary: %s", output_paths.postal_summary_csv)
    LOGGER.info("Saved combined postal figure: %s", output_paths.postal_curves_png)
    LOGGER.info("Saved %d individual postal figures: %s", len(individual_paths), output_paths.individual_dir)
    LOGGER.info("Saved regional results: %s", output_paths.regional_csv)
    LOGGER.info("Saved regional figure: %s", output_paths.regional_figure_png)
    LOGGER.info("Saved analysis summary: %s", output_paths.summary_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
