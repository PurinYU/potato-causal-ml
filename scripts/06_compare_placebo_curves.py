#!/usr/bin/env python3
"""
compare_placebo_curves.py
=========================
Compare the observed and within-postal placebo Random Forest dose-response
curves for one seasonal treatment (SS, MS, or LS).

PURPOSE
-------
This script reads the curve exports produced by:

1. ``s_learner_rf_estimation.py`` (observed treatment); and
2. ``rf_placebo_refutation.py`` (within-postal shuffled treatment).

It merges the curves by PostalCode and treatment-grid value, computes
postal-code-level curve-flatness metrics, summarizes the paired real-versus-
placebo differences, optionally conducts paired one-sided Wilcoxon signed-rank
tests, and produces a publication-ready comparison figure.

IMPORTANT CHANGE FROM THE ORIGINAL SCRIPT
-----------------------------------------
The comparison is performed over the complete treatment grid contained in the
curve exports. No fixed common-support interval is imposed, and no boundary
interpolation is performed. Because the placebo generator uses the observed
curve file as its grid reference, both curve files are expected to contain the
same PostalCode x t keys.

DEFAULT INPUTS
--------------
Observed curves:
    outputs/s_learner_rf/{SEASON}/
        {SEASON}_rf_postal_dose_response_curves.csv

Placebo curves:
    outputs/placebo_refutation/{SEASON}/
        {SEASON}_rf_placebo_postal_dose_response_curves.csv

DEFAULT EXECUTION
-----------------
    python compare_placebo_curves.py --season MS

OUTPUTS
-------
For ``--season MS``, files are written to
``outputs/placebo_refutation/MS/comparison/``:

    MS_real_vs_placebo_curves.csv
    MS_real_vs_placebo_flatness_postal_metrics.csv
    MS_real_vs_placebo_flatness_summary.csv
    MS_real_vs_placebo_flatness_comparison.png

FLATNESS METRICS
----------------
For each postal code and curve type, the script computes:

* response span: max(y) - min(y);
* endpoint change and absolute endpoint change;
* mean absolute slope;
* root-mean-square slope;
* linear trend slope and its absolute value; and
* total variation.

Larger nonnegative values indicate a less-flat, more structured curve. The
one-sided Wilcoxon test evaluates whether observed-curve flatness metrics are
larger than their paired placebo values.

DEPENDENCIES
------------
    pip install pandas numpy matplotlib scipy

SciPy is optional. When unavailable, the descriptive comparison is still
completed and Wilcoxon fields are left blank.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from scipy.stats import wilcoxon
except ImportError:  # pragma: no cover - optional dependency
    wilcoxon = None


LOGGER = logging.getLogger("compare_placebo_curves")

VALID_SEASONS = ("SS", "MS", "LS")
POSTAL_DEFAULT = "PostalCode"
REAL_CURVES_ROOT_DEFAULT = Path("outputs/s_learner_rf")
PLACEBO_ROOT_DEFAULT = Path("outputs/placebo_refutation")

NONNEGATIVE_METRICS = (
    "response_span",
    "abs_endpoint_change",
    "mean_abs_slope",
    "rms_slope",
    "abs_linear_slope",
    "total_variation",
)

PLOT_METRICS = (
    "response_span",
    "mean_abs_slope",
    "rms_slope",
    "total_variation",
)

METRIC_LABELS = {
    "response_span": "Response span\n(t/ac)",
    "mean_abs_slope": "Mean absolute slope\n(t/ac per mm)",
    "rms_slope": "RMS slope\n(t/ac per mm)",
    "total_variation": "Total variation\n(t/ac)",
}


def standardize_postal_codes(series: pd.Series) -> pd.Series:
    """Standardize postal codes to uppercase without embedded spaces."""
    return (
        series.astype("string")
        .str.strip()
        .str.upper()
        .str.replace(r"\s+", "", regex=True)
    )


def read_curve_file(
    path: Path,
    *,
    postal_column: str,
    curve_label: str,
) -> pd.DataFrame:
    """Read and validate one observed/placebo curve export."""
    if not path.exists():
        raise FileNotFoundError(f"{curve_label} curve file not found: {path}")

    frame = pd.read_csv(path)
    frame.columns = [str(column).strip() for column in frame.columns]
    required = [postal_column, "t", "yhat"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{curve_label} curve file is missing columns: {missing}")

    frame[postal_column] = standardize_postal_codes(frame[postal_column])
    frame["t"] = pd.to_numeric(frame["t"], errors="coerce")
    frame["yhat"] = pd.to_numeric(frame["yhat"], errors="coerce")
    frame = frame.dropna(subset=[postal_column, "t", "yhat"]).copy()

    if frame.empty:
        raise ValueError(f"{curve_label} curve file contains no usable rows.")

    # Rounding is used only for a stable merge key. The original t value is kept.
    frame["_t_key"] = frame["t"].round(10)
    duplicated = frame.duplicated([postal_column, "_t_key"], keep=False)
    if duplicated.any():
        examples = frame.loc[duplicated, [postal_column, "t"]].head(10)
        raise ValueError(
            f"{curve_label} curves contain duplicated PostalCode x t rows. "
            f"Examples: {examples.to_dict('records')}"
        )

    return frame[[postal_column, "t", "_t_key", "yhat"]].copy()


def validate_complete_global_grid(
    frame: pd.DataFrame,
    *,
    postal_column: str,
    label: str,
) -> np.ndarray:
    """Require the same ordered treatment grid for every postal code."""
    reference_grid: np.ndarray | None = None
    invalid_postals: list[str] = []

    for postal_code, group in frame.groupby(postal_column, sort=True):
        grid = np.sort(group["_t_key"].to_numpy(dtype=float))
        if reference_grid is None:
            reference_grid = grid
        elif grid.shape != reference_grid.shape or not np.allclose(
            grid, reference_grid, rtol=0.0, atol=1e-10
        ):
            invalid_postals.append(str(postal_code))

    if reference_grid is None or reference_grid.size < 2:
        raise ValueError(f"{label} curves do not contain a valid treatment grid.")
    if invalid_postals:
        raise ValueError(
            f"{label} curves do not use one global grid for every postal code. "
            f"Affected postal codes: {invalid_postals}"
        )
    return reference_grid


def merge_real_and_placebo(
    real: pd.DataFrame,
    placebo: pd.DataFrame,
    *,
    postal_column: str,
) -> pd.DataFrame:
    """Strictly merge observed and placebo curves on PostalCode x t."""
    real_keys = set(zip(real[postal_column], real["_t_key"]))
    placebo_keys = set(zip(placebo[postal_column], placebo["_t_key"]))

    missing_placebo = real_keys - placebo_keys
    missing_real = placebo_keys - real_keys
    if missing_placebo or missing_real:
        raise ValueError(
            "Observed and placebo curves do not contain identical PostalCode x t "
            "keys. "
            f"Missing from placebo: {len(missing_placebo)}; "
            f"missing from observed: {len(missing_real)}."
        )

    merged = real.merge(
        placebo,
        on=[postal_column, "_t_key"],
        how="inner",
        suffixes=("_real_source", "_placebo_source"),
        validate="one_to_one",
    )

    if not np.allclose(
        merged["t_real_source"],
        merged["t_placebo_source"],
        rtol=0.0,
        atol=1e-10,
    ):
        raise ValueError("Observed and placebo treatment-grid values do not align.")

    output = merged.rename(
        columns={
            "t_real_source": "t",
            "yhat_real_source": "yhat_real",
            "yhat_placebo_source": "yhat_placebo",
        }
    )[
        [postal_column, "t", "yhat_real", "yhat_placebo"]
    ].sort_values([postal_column, "t"])

    return output.reset_index(drop=True)


def trapezoidal_integral(y: np.ndarray, x: np.ndarray) -> float:
    """Use the current or legacy NumPy trapezoidal-integration function."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def compute_flatness_metrics(t: Sequence[float], y: Sequence[float]) -> dict[str, float]:
    """Compute curve-shape metrics over the complete exported treatment grid."""
    treatment = np.asarray(t, dtype=float)
    response = np.asarray(y, dtype=float)

    valid = np.isfinite(treatment) & np.isfinite(response)
    treatment = treatment[valid]
    response = response[valid]

    order = np.argsort(treatment)
    treatment = treatment[order]
    response = response[order]

    if treatment.size < 2 or np.unique(treatment).size < 2:
        return {
            "response_span": np.nan,
            "endpoint_change": np.nan,
            "abs_endpoint_change": np.nan,
            "mean_abs_slope": np.nan,
            "rms_slope": np.nan,
            "linear_slope": np.nan,
            "abs_linear_slope": np.nan,
            "total_variation": np.nan,
        }

    treatment_range = float(treatment[-1] - treatment[0])
    if treatment_range <= 0:
        raise ValueError("Treatment grid must be strictly increasing.")

    derivative = np.gradient(response, treatment)
    linear_slope = float(np.polyfit(treatment, response, 1)[0])
    endpoint_change = float(response[-1] - response[0])

    return {
        "response_span": float(np.max(response) - np.min(response)),
        "endpoint_change": endpoint_change,
        "abs_endpoint_change": abs(endpoint_change),
        "mean_abs_slope": trapezoidal_integral(
            np.abs(derivative), treatment
        )
        / treatment_range,
        "rms_slope": float(
            np.sqrt(
                trapezoidal_integral(derivative**2, treatment)
                / treatment_range
            )
        ),
        "linear_slope": linear_slope,
        "abs_linear_slope": abs(linear_slope),
        "total_variation": float(np.sum(np.abs(np.diff(response)))),
    }


def compute_postal_metrics(
    merged_curves: pd.DataFrame,
    *,
    postal_column: str,
) -> pd.DataFrame:
    """Compute paired observed/placebo metrics for every postal code."""
    rows: list[dict[str, Any]] = []

    for postal_code, group in merged_curves.groupby(postal_column, sort=True):
        group = group.sort_values("t")
        treatment = group["t"].to_numpy(dtype=float)
        real_metrics = compute_flatness_metrics(treatment, group["yhat_real"])
        placebo_metrics = compute_flatness_metrics(
            treatment, group["yhat_placebo"]
        )

        row: dict[str, Any] = {
            postal_column: str(postal_code),
            "t_min": float(treatment.min()),
            "t_max": float(treatment.max()),
            "n_grid_points": int(treatment.size),
        }

        for metric_name, real_value in real_metrics.items():
            placebo_value = placebo_metrics[metric_name]
            row[f"{metric_name}_real"] = real_value
            row[f"{metric_name}_placebo"] = placebo_value
            row[f"{metric_name}_real_minus_placebo"] = real_value - placebo_value

            if metric_name in NONNEGATIVE_METRICS:
                if np.isfinite(real_value) and not np.isclose(real_value, 0.0):
                    ratio = placebo_value / real_value
                    row[f"{metric_name}_placebo_to_real_ratio"] = ratio
                    row[f"{metric_name}_placebo_flatter_pct"] = 100.0 * (1.0 - ratio)
                else:
                    row[f"{metric_name}_placebo_to_real_ratio"] = np.nan
                    row[f"{metric_name}_placebo_flatter_pct"] = np.nan

        rows.append(row)

    return pd.DataFrame(rows)


def safe_wilcoxon_greater(real: pd.Series, placebo: pd.Series) -> dict[str, Any]:
    """Run a paired one-sided Wilcoxon test when SciPy and variation permit."""
    valid = pd.DataFrame({"real": real, "placebo": placebo}).dropna()
    result: dict[str, Any] = {
        "n_pairs": int(len(valid)),
        "wilcoxon_statistic": np.nan,
        "wilcoxon_real_greater_than_placebo_p": np.nan,
    }

    if wilcoxon is None or len(valid) < 3:
        return result

    differences = valid["real"].to_numpy() - valid["placebo"].to_numpy()
    if np.allclose(differences, 0.0):
        return result

    try:
        statistic, p_value = wilcoxon(
            valid["real"],
            valid["placebo"],
            alternative="greater",
            zero_method="wilcox",
        )
    except ValueError:
        return result

    result["wilcoxon_statistic"] = float(statistic)
    result["wilcoxon_real_greater_than_placebo_p"] = float(p_value)
    return result


def summarize_metrics(postal_metrics: pd.DataFrame) -> pd.DataFrame:
    """Create descriptive and paired-test summaries for primary metrics."""
    rows: list[dict[str, Any]] = []

    for metric in NONNEGATIVE_METRICS:
        real = postal_metrics[f"{metric}_real"]
        placebo = postal_metrics[f"{metric}_placebo"]
        difference = postal_metrics[f"{metric}_real_minus_placebo"]
        ratio = postal_metrics[f"{metric}_placebo_to_real_ratio"]
        flatter = postal_metrics[f"{metric}_placebo_flatter_pct"]

        rows.append(
            {
                "metric": metric,
                "real_mean": float(real.mean()),
                "real_median": float(real.median()),
                "real_q25": float(real.quantile(0.25)),
                "real_q75": float(real.quantile(0.75)),
                "placebo_mean": float(placebo.mean()),
                "placebo_median": float(placebo.median()),
                "placebo_q25": float(placebo.quantile(0.25)),
                "placebo_q75": float(placebo.quantile(0.75)),
                "real_minus_placebo_mean": float(difference.mean()),
                "real_minus_placebo_median": float(difference.median()),
                "placebo_to_real_ratio_mean": float(ratio.mean()),
                "placebo_to_real_ratio_median": float(ratio.median()),
                "placebo_flatter_pct_mean": float(flatter.mean()),
                "placebo_flatter_pct_median": float(flatter.median()),
                **safe_wilcoxon_greater(real, placebo),
            }
        )

    return pd.DataFrame(rows)


def styled_boxplot(ax: plt.Axes, data: list[pd.Series]) -> None:
    """Draw a black-and-white distinguishable Real/Placebo boxplot."""
    common = dict(
        patch_artist=True,
        widths=0.55,
        medianprops={"color": "black", "linewidth": 1.6},
        boxprops={"edgecolor": "black", "linewidth": 1.1},
        whiskerprops={"color": "black", "linewidth": 1.0},
        capprops={"color": "black", "linewidth": 1.0},
        flierprops={
            "marker": "o",
            "markerfacecolor": "white",
            "markeredgecolor": "black",
            "markersize": 4,
            "alpha": 0.7,
        },
    )

    try:
        box = ax.boxplot(data, tick_labels=["Real", "Placebo"], **common)
    except TypeError:  # Matplotlib versions before tick_labels
        box = ax.boxplot(data, labels=["Real", "Placebo"], **common)

    boxes = box["boxes"]
    boxes[0].set_facecolor("white")
    boxes[0].set_hatch("///")
    boxes[1].set_facecolor("white")
    boxes[1].set_hatch("...")


def make_comparison_figure(
    postal_metrics: pd.DataFrame,
    *,
    treatment: str,
    output_path: Path,
) -> None:
    """Create the four-panel real-versus-placebo flatness figure."""
    fig, axes = plt.subplots(1, len(PLOT_METRICS), figsize=(14, 4.4))

    for ax, metric in zip(axes, PLOT_METRICS):
        data = [
            postal_metrics[f"{metric}_real"].dropna(),
            postal_metrics[f"{metric}_placebo"].dropna(),
        ]
        styled_boxplot(ax, data)
        ax.set_title(METRIC_LABELS[metric], fontsize=11)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        f"Observed vs Placebo Curve Flatness — {treatment}",
        fontsize=14,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def resolve_paths(
    args: argparse.Namespace,
    season: str,
) -> tuple[Path, Path, Path]:
    """Resolve season-aware input and output paths."""
    real_path = (
        Path(args.real_curves_path)
        if args.real_curves_path
        else Path(args.real_curves_root)
        / season
        / f"{season}_rf_postal_dose_response_curves.csv"
    )
    placebo_path = (
        Path(args.placebo_curves_path)
        if args.placebo_curves_path
        else Path(args.placebo_root)
        / season
        / f"{season}_rf_placebo_postal_dose_response_curves.csv"
    )
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path(args.placebo_root) / season / "comparison"
    )
    return real_path, placebo_path, output_dir


def run_comparison(args: argparse.Namespace) -> dict[str, str]:
    """Run the full-grid observed-versus-placebo curve comparison."""
    season = args.season.upper()
    if season not in VALID_SEASONS:
        raise ValueError(f"season must be one of {VALID_SEASONS}; received {season!r}.")

    treatment = f"{season} Water Def Excess"
    real_path, placebo_path, output_dir = resolve_paths(args, season)
    output_dir.mkdir(parents=True, exist_ok=True)

    real = read_curve_file(
        real_path,
        postal_column=args.postal_column,
        curve_label="Observed",
    )
    placebo = read_curve_file(
        placebo_path,
        postal_column=args.postal_column,
        curve_label="Placebo",
    )

    real_grid = validate_complete_global_grid(
        real,
        postal_column=args.postal_column,
        label="Observed",
    )
    placebo_grid = validate_complete_global_grid(
        placebo,
        postal_column=args.postal_column,
        label="Placebo",
    )
    if real_grid.shape != placebo_grid.shape or not np.allclose(
        real_grid, placebo_grid, rtol=0.0, atol=1e-10
    ):
        raise ValueError("Observed and placebo files use different treatment grids.")

    merged = merge_real_and_placebo(
        real,
        placebo,
        postal_column=args.postal_column,
    )
    postal_metrics = compute_postal_metrics(
        merged,
        postal_column=args.postal_column,
    )
    summary = summarize_metrics(postal_metrics).round(8)

    merged_path = output_dir / f"{season}_real_vs_placebo_curves.csv"
    postal_metrics_path = (
        output_dir / f"{season}_real_vs_placebo_flatness_postal_metrics.csv"
    )
    summary_path = output_dir / f"{season}_real_vs_placebo_flatness_summary.csv"
    figure_path = output_dir / f"{season}_real_vs_placebo_flatness_comparison.png"

    merged.to_csv(merged_path, index=False)
    postal_metrics.to_csv(postal_metrics_path, index=False)
    summary.to_csv(summary_path, index=False)
    make_comparison_figure(
        postal_metrics,
        treatment=treatment,
        output_path=figure_path,
    )

    LOGGER.info("Compared %d postal-code curves on %d grid points.",
                merged[args.postal_column].nunique(), len(real_grid))
    LOGGER.info("Full treatment grid: %.4f to %.4f", real_grid[0], real_grid[-1])
    LOGGER.info("Saved merged curves to %s", merged_path)
    LOGGER.info("Saved postal metrics to %s", postal_metrics_path)
    LOGGER.info("Saved summary to %s", summary_path)
    LOGGER.info("Saved figure to %s", figure_path)

    return {
        "merged_curves": str(merged_path),
        "postal_metrics": str(postal_metrics_path),
        "summary": str(summary_path),
        "figure": str(figure_path),
    }


def build_parser() -> argparse.ArgumentParser:
    """Build command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Compare observed and placebo S-learner curves over the full grid."
    )
    parser.add_argument("--season", required=True, choices=VALID_SEASONS)
    parser.add_argument("--postal-column", default=POSTAL_DEFAULT)
    parser.add_argument("--real-curves-root", default=str(REAL_CURVES_ROOT_DEFAULT))
    parser.add_argument("--placebo-root", default=str(PLACEBO_ROOT_DEFAULT))
    parser.add_argument("--real-curves-path", default=None)
    parser.add_argument("--placebo-curves-path", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser


def main() -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)s | %(message)s",
    )
    try:
        run_comparison(args)
    except Exception as exc:
        LOGGER.error("%s", exc)
        if args.log_level == "DEBUG":
            raise
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
