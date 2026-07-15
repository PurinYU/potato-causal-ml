#!/usr/bin/env python3
"""
soil_heterogeneity_analysis.py
==============================


The script links the postal-level soil variables in the merged study dataset to
response indicators derived from the smoothed Random Forest S-learner curves
exported by ``dose_response_marginal_analysis.py``.

Default inputs
--------------
Merged postal-year study dataset:
    data_path/merged_yield_climate_soil.csv

Smoothed postal curves and marginal returns:
    outputs/dose_response_analysis/{STAGE}/
        {STAGE}_postal_smoothed_marginal_returns.csv

Expected columns
----------------
Merged dataset:
    PostalCode
    selected soil-property columns

Smoothed curve file:
    PostalCode
    t
    yhat_sg
    marginal_return

Optional curve column:
    supported_flag

Default outputs
---------------
Under ``outputs/soil_heterogeneity/{STAGE}/``:

    {STAGE}_postal_curve_response_indicators.csv
    {STAGE}_postal_soil_response_indicators.csv
    {STAGE}_soil_response_spearman_rho.csv
    {STAGE}_soil_response_spearman_p_values.csv
    {STAGE}_soil_response_spearman_fdr_p_values.csv
    {STAGE}_soil_response_pair_counts.csv
    {STAGE}_soil_response_associations_long.csv
    {STAGE}_soil_response_association_heatmap.png
    {STAGE}_soil_heterogeneity_report.json

Examples
--------
    python soil_heterogeneity_analysis.py --stage MS

    python soil_heterogeneity_analysis.py \
        --stage LS \
        --data-path data_path/merged_yield_climate_soil.csv

    python soil_heterogeneity_analysis.py \
        --stage MS \
        --soil-columns COFRAG VFSAND TSAND TSILT TCLAY CEC KP0 KP1500 BD

Methodological notes
--------------------
* Soil properties are aggregated to one mean value per postal code.
* The effective response range is the span of treatment-grid values inside the
  configured focus interval where marginal return exceeds the configured
  threshold.
* Yield at the severe and moderate treatment values is obtained by linear
  interpolation on each smoothed postal curve.
* Spearman rank correlations are calculated across postal codes using pairwise
  complete observations.
* Raw p-values and Benjamini-Hochberg false-discovery-rate-adjusted p-values are
  both exported. The figure uses raw p-values for significance symbols by
  default to reproduce the original analysis; this can be changed with
  ``--significance-source fdr`` or disabled with ``none``.
"""

from __future__ import annotations

import argparse
import json
import logging
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import ConstantInputWarning, spearmanr


LOGGER = logging.getLogger("soil_heterogeneity_analysis")
VALID_STAGES = ("SS", "MS", "LS")

POSTAL_COLUMN = "PostalCode"
TREATMENT_GRID_COLUMN = "t"
SMOOTHED_YIELD_COLUMN = "yhat_sg"
MARGINAL_RETURN_COLUMN = "marginal_return"
SUPPORTED_COLUMN = "supported_flag"


@dataclass(frozen=True)
class StageSettings:
    """Stage-specific response-indicator definitions."""

    stage: str
    short_display: str
    long_display: str
    focus_low_mm: float
    focus_high_mm: float
    marginal_return_threshold: float
    severe_treatment_mm: float
    moderate_treatment_mm: float


STAGE_SETTINGS: dict[str, StageSettings] = {
    "SS": StageSettings(
        stage="SS",
        short_display="ES",
        long_display="Early-season",
        focus_low_mm=-60.0,
        focus_high_mm=0.0,
        marginal_return_threshold=0.01,
        severe_treatment_mm=-60.0,
        moderate_treatment_mm=0.0,
    ),
    "MS": StageSettings(
        stage="MS",
        short_display="MS",
        long_display="Mid-season",
        focus_low_mm=-150.0,
        focus_high_mm=-100.0,
        marginal_return_threshold=0.01,
        severe_treatment_mm=-150.0,
        moderate_treatment_mm=-100.0,
    ),
    "LS": StageSettings(
        stage="LS",
        short_display="LS",
        long_display="Late-season",
        focus_low_mm=-70.0,
        focus_high_mm=20.0,
        marginal_return_threshold=0.005,
        severe_treatment_mm=-50.0,
        moderate_treatment_mm=0.0,
    ),
}


DEFAULT_SOIL_COLUMNS = [
    "COFRAG",
    "VFSAND",
    "TSAND",
    "TSILT",
    "TCLAY",
    "CEC",
    "KP0",
    "KP1500",
    "BD",
]

SOIL_FULL_NAMES = {
    "COFRAG": "Coarse fragments",
    "VFSAND": "Very fine sand",
    "TSAND": "Total sand",
    "TSILT": "Total silt",
    "TCLAY": "Total clay",
    "ORGCARB": "Organic carbon",
    "PHCA": r"pH in CaCl$_2$",
    "PH2": "pH in water",
    "BASES": "Base saturation",
    "CEC": "Cation exchange capacity",
    "KSAT": "Saturated hydraulic conductivity",
    "KP0": "Water retention at 0 kPa",
    "KP33": "Water retention at 33 kPa",
    "KP1500": "Water retention at 1500 kPa",
    "BD": "Bulk density",
    "AWC": "Available water capacity",
}

INDICATOR_FULL_NAMES = {
    "effective_range_width_mm": "Effective range width",
    "average_marginal_return_effective": "Average MR in effective range",
    "maximum_predicted_yield_t_ac": "Maximum predicted yield",
    "yield_gain_severe_to_moderate_t_ac": "Yield gain: severe to moderate",
}


@dataclass(frozen=True)
class OutputPaths:
    output_dir: Path
    indicator_csv: Path
    merged_csv: Path
    rho_csv: Path
    p_csv: Path
    fdr_csv: Path
    pair_count_csv: Path
    long_csv: Path
    heatmap_png: Path
    report_json: Path


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate postal-level Spearman associations between soil "
            "properties and seasonal response-curve indicators."
        )
    )
    parser.add_argument(
        "--stage",
        choices=VALID_STAGES,
        default="MS",
        help="Seasonal treatment stage. Default: MS.",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("data_path/merged_yield_climate_soil.csv"),
        help=(
            "Merged postal-year study dataset. Default: "
            "data_path/merged_yield_climate_soil.csv."
        ),
    )
    parser.add_argument(
        "--curve-path",
        type=Path,
        default=None,
        help=(
            "Smoothed postal-curve CSV. Default: "
            "outputs/dose_response_analysis/{STAGE}/"
            "{STAGE}_postal_smoothed_marginal_returns.csv."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Default: outputs/soil_heterogeneity/{STAGE}.",
    )
    parser.add_argument(
        "--postal-column",
        default=POSTAL_COLUMN,
        help="Postal-code column in the merged dataset. Default: PostalCode.",
    )
    parser.add_argument(
        "--curve-postal-column",
        default=POSTAL_COLUMN,
        help="Postal-code column in the curve file. Default: PostalCode.",
    )
    parser.add_argument(
        "--t-column",
        default=TREATMENT_GRID_COLUMN,
        help="Treatment-grid column in the curve file. Default: t.",
    )
    parser.add_argument(
        "--yield-column",
        default=SMOOTHED_YIELD_COLUMN,
        help="Smoothed predicted-yield column. Default: yhat_sg.",
    )
    parser.add_argument(
        "--marginal-return-column",
        default=MARGINAL_RETURN_COLUMN,
        help="Marginal-return column. Default: marginal_return.",
    )
    parser.add_argument(
        "--soil-columns",
        nargs="+",
        default=DEFAULT_SOIL_COLUMNS,
        help=(
            "Soil-property columns to include. Default: "
            + " ".join(DEFAULT_SOIL_COLUMNS)
        ),
    )
    parser.add_argument(
        "--focus-low",
        type=float,
        default=None,
        help="Lower limit of the effective-range search interval in mm.",
    )
    parser.add_argument(
        "--focus-high",
        type=float,
        default=None,
        help="Upper limit of the effective-range search interval in mm.",
    )
    parser.add_argument(
        "--mr-threshold",
        type=float,
        default=None,
        help="Marginal-return threshold defining an effective grid point.",
    )
    parser.add_argument(
        "--severe-treatment",
        type=float,
        default=None,
        help="Severe-deficit treatment value used for yield-gain calculation.",
    )
    parser.add_argument(
        "--moderate-treatment",
        type=float,
        default=None,
        help="Moderate-deficit treatment value used for yield-gain calculation.",
    )
    parser.add_argument(
        "--include-yield-gain",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Include predicted yield gain from severe to moderate deficit as a "
            "curve indicator. Default: enabled."
        ),
    )
    parser.add_argument(
        "--supported-only",
        action="store_true",
        help=(
            "Restrict response-indicator calculations to rows where "
            "supported_flag is true. Default: use the complete estimated grid."
        ),
    )
    parser.add_argument(
        "--minimum-pairs",
        type=int,
        default=3,
        help="Minimum complete postal-code pairs required for a correlation. Default: 3.",
    )
    parser.add_argument(
        "--significance-source",
        choices=("raw", "fdr", "none"),
        default="raw",
        help=(
            "P-values used for heatmap significance symbols. Default: raw. "
            "The script always exports both raw and FDR-adjusted p-values."
        ),
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Figure resolution. Default: 300 dpi.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed processing messages.",
    )
    return parser.parse_args(argv)


def resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, OutputPaths]:
    stage = args.stage
    curve_path = args.curve_path or Path(
        f"outputs/dose_response_analysis/{stage}/"
        f"{stage}_postal_smoothed_marginal_returns.csv"
    )
    output_dir = args.output_dir or Path(f"outputs/soil_heterogeneity/{stage}")

    outputs = OutputPaths(
        output_dir=output_dir,
        indicator_csv=output_dir / f"{stage}_postal_curve_response_indicators.csv",
        merged_csv=output_dir / f"{stage}_postal_soil_response_indicators.csv",
        rho_csv=output_dir / f"{stage}_soil_response_spearman_rho.csv",
        p_csv=output_dir / f"{stage}_soil_response_spearman_p_values.csv",
        fdr_csv=output_dir / f"{stage}_soil_response_spearman_fdr_p_values.csv",
        pair_count_csv=output_dir / f"{stage}_soil_response_pair_counts.csv",
        long_csv=output_dir / f"{stage}_soil_response_associations_long.csv",
        heatmap_png=output_dir / f"{stage}_soil_response_association_heatmap.png",
        report_json=output_dir / f"{stage}_soil_heterogeneity_report.json",
    )
    return args.data_path, curve_path, outputs


def standardize_postal_code(series: pd.Series) -> pd.Series:
    """Return uppercase postal codes without internal whitespace."""
    return (
        series.astype("string")
        .str.upper()
        .str.replace(r"\s+", "", regex=True)
        .str.strip()
    )


def require_columns(df: pd.DataFrame, columns: Sequence[str], source: Path) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}")


def coerce_numeric(df: pd.DataFrame, columns: Sequence[str], source_name: str) -> pd.DataFrame:
    """Convert selected columns to numeric and report newly introduced missing values."""
    result = df.copy()
    for column in columns:
        before_missing = int(result[column].isna().sum())
        result[column] = pd.to_numeric(result[column], errors="coerce")
        after_missing = int(result[column].isna().sum())
        introduced = after_missing - before_missing
        if introduced > 0:
            LOGGER.warning(
                "%s: numeric conversion introduced %d missing values in '%s'.",
                source_name,
                introduced,
                column,
            )
    return result


def parse_bool_series(series: pd.Series) -> pd.Series:
    """Parse common CSV representations of boolean support flags."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    normalized = series.astype("string").str.strip().str.lower()
    truthy = {"true", "1", "yes", "y", "t"}
    falsy = {"false", "0", "no", "n", "f", ""}
    unknown = normalized[~normalized.isin(truthy | falsy) & normalized.notna()].unique()
    if len(unknown) > 0:
        LOGGER.warning(
            "Unrecognized supported_flag values were treated as false: %s",
            sorted(map(str, unknown)),
        )
    return normalized.isin(truthy)


def load_inputs(
    data_path: Path,
    curve_path: Path,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not data_path.exists():
        raise FileNotFoundError(f"Merged study dataset not found: {data_path}")
    if not curve_path.exists():
        raise FileNotFoundError(
            f"Smoothed curve file not found: {curve_path}\n"
            "Run dose_response_marginal_analysis.py for this stage first, or "
            "provide --curve-path."
        )

    data_df = pd.read_csv(data_path)
    curve_df = pd.read_csv(curve_path)
    data_df.columns = data_df.columns.astype(str).str.strip()
    curve_df.columns = curve_df.columns.astype(str).str.strip()

    require_columns(
        data_df,
        [args.postal_column, *args.soil_columns],
        data_path,
    )
    require_columns(
        curve_df,
        [
            args.curve_postal_column,
            args.t_column,
            args.yield_column,
            args.marginal_return_column,
        ],
        curve_path,
    )

    data_df[POSTAL_COLUMN] = standardize_postal_code(data_df[args.postal_column])
    curve_df[POSTAL_COLUMN] = standardize_postal_code(
        curve_df[args.curve_postal_column]
    )

    data_df = coerce_numeric(data_df, args.soil_columns, str(data_path))
    curve_df = coerce_numeric(
        curve_df,
        [args.t_column, args.yield_column, args.marginal_return_column],
        str(curve_path),
    )

    if SUPPORTED_COLUMN in curve_df.columns:
        curve_df[SUPPORTED_COLUMN] = parse_bool_series(curve_df[SUPPORTED_COLUMN])

    data_df = data_df.dropna(subset=[POSTAL_COLUMN]).copy()
    curve_df = curve_df.dropna(
        subset=[
            POSTAL_COLUMN,
            args.t_column,
            args.yield_column,
            args.marginal_return_column,
        ]
    ).copy()

    duplicate_keys = curve_df.duplicated(
        subset=[POSTAL_COLUMN, args.t_column], keep=False
    )
    if duplicate_keys.any():
        examples = (
            curve_df.loc[duplicate_keys, [POSTAL_COLUMN, args.t_column]]
            .drop_duplicates()
            .head(10)
            .to_dict("records")
        )
        raise ValueError(
            "Curve input must contain one row per PostalCode × t. "
            f"Duplicate examples: {examples}"
        )

    if args.supported_only and SUPPORTED_COLUMN not in curve_df.columns:
        raise ValueError(
            "--supported-only was requested, but the curve file has no "
            f"'{SUPPORTED_COLUMN}' column."
        )

    return data_df, curve_df


def aggregate_postal_soil(
    data_df: pd.DataFrame,
    soil_columns: Sequence[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Aggregate soil properties to postal means and identify varying properties."""
    postal_soil = (
        data_df.groupby(POSTAL_COLUMN, as_index=False, observed=True)[list(soil_columns)]
        .mean()
        .sort_values(POSTAL_COLUMN)
        .reset_index(drop=True)
    )

    varying_columns: list[str] = []
    for column in soil_columns:
        within_nunique = data_df.groupby(POSTAL_COLUMN, observed=True)[column].nunique(
            dropna=True
        )
        if (within_nunique > 1).any():
            varying_columns.append(column)

    if varying_columns:
        LOGGER.warning(
            "These soil columns vary within at least one postal code and were "
            "aggregated by their postal mean: %s",
            varying_columns,
        )

    return postal_soil, varying_columns


def interpolate_curve_value(t: np.ndarray, y: np.ndarray, target: float) -> float:
    """Linearly interpolate y(target); return NaN when target is outside the grid."""
    finite = np.isfinite(t) & np.isfinite(y)
    t_valid = np.asarray(t[finite], dtype=float)
    y_valid = np.asarray(y[finite], dtype=float)
    if t_valid.size < 2:
        return float("nan")
    order = np.argsort(t_valid)
    t_valid = t_valid[order]
    y_valid = y_valid[order]
    if target < t_valid[0] or target > t_valid[-1]:
        return float("nan")
    return float(np.interp(target, t_valid, y_valid))


def compute_curve_indicators(
    curve_df: pd.DataFrame,
    *,
    t_column: str,
    yield_column: str,
    marginal_return_column: str,
    focus_low: float,
    focus_high: float,
    mr_threshold: float,
    severe_treatment: float,
    moderate_treatment: float,
    include_yield_gain: bool,
    supported_only: bool,
) -> pd.DataFrame:
    """Extract one row of response-curve indicators per postal code."""
    if focus_low >= focus_high:
        raise ValueError("focus_low must be smaller than focus_high.")
    if severe_treatment >= moderate_treatment:
        LOGGER.warning(
            "Severe treatment (%.3f) is not lower than moderate treatment (%.3f).",
            severe_treatment,
            moderate_treatment,
        )

    indicator_rows: list[dict[str, Any]] = []

    for postal_code, group in curve_df.groupby(POSTAL_COLUMN, sort=True, observed=True):
        group = group.sort_values(t_column).reset_index(drop=True)
        analysis_group = group
        if supported_only:
            analysis_group = group[group[SUPPORTED_COLUMN]].copy()

        focus = analysis_group[
            analysis_group[t_column].between(focus_low, focus_high, inclusive="both")
        ].copy()
        effective = focus[focus[marginal_return_column] > mr_threshold].copy()

        if effective.empty:
            effective_low = float("nan")
            effective_high = float("nan")
            effective_width = 0.0
            average_mr = float("nan")
            maximum_mr = float("nan")
        else:
            effective_low = float(effective[t_column].min())
            effective_high = float(effective[t_column].max())
            effective_width = float(effective_high - effective_low)
            average_mr = float(effective[marginal_return_column].mean())
            maximum_mr = float(effective[marginal_return_column].max())

        maximum_predicted_yield = (
            float(analysis_group[yield_column].max())
            if not analysis_group.empty
            else float("nan")
        )

        t_values = analysis_group[t_column].to_numpy(dtype=float)
        y_values = analysis_group[yield_column].to_numpy(dtype=float)
        y_severe = interpolate_curve_value(t_values, y_values, severe_treatment)
        y_moderate = interpolate_curve_value(t_values, y_values, moderate_treatment)
        yield_gain = (
            float(y_moderate - y_severe)
            if np.isfinite(y_severe) and np.isfinite(y_moderate)
            else float("nan")
        )

        row: dict[str, Any] = {
            POSTAL_COLUMN: postal_code,
            "n_curve_grid_points": int(len(group)),
            "n_analysis_grid_points": int(len(analysis_group)),
            "n_focus_grid_points": int(len(focus)),
            "n_effective_grid_points": int(len(effective)),
            "focus_range_low_mm": float(focus_low),
            "focus_range_high_mm": float(focus_high),
            "marginal_return_threshold_t_ac_per_mm": float(mr_threshold),
            "effective_range_low_mm": effective_low,
            "effective_range_high_mm": effective_high,
            "effective_range_width_mm": effective_width,
            "average_marginal_return_effective": average_mr,
            "maximum_marginal_return_effective": maximum_mr,
            "maximum_predicted_yield_t_ac": maximum_predicted_yield,
            "severe_treatment_mm": float(severe_treatment),
            "moderate_treatment_mm": float(moderate_treatment),
            "predicted_yield_at_severe_t_ac": y_severe,
            "predicted_yield_at_moderate_t_ac": y_moderate,
        }
        if include_yield_gain:
            row["yield_gain_severe_to_moderate_t_ac"] = yield_gain
        indicator_rows.append(row)

    if not indicator_rows:
        raise ValueError("No postal-code curve indicators could be calculated.")

    return pd.DataFrame(indicator_rows).sort_values(POSTAL_COLUMN).reset_index(drop=True)


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment while preserving NaN locations."""
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(values.shape, np.nan, dtype=float)
    finite_mask = np.isfinite(values)
    finite_values = values[finite_mask]
    if finite_values.size == 0:
        return adjusted

    order = np.argsort(finite_values)
    ranked = finite_values[order]
    m = len(ranked)
    raw_adjusted = ranked * m / np.arange(1, m + 1)
    monotone_adjusted = np.minimum.accumulate(raw_adjusted[::-1])[::-1]
    monotone_adjusted = np.clip(monotone_adjusted, 0.0, 1.0)

    restored = np.empty_like(monotone_adjusted)
    restored[order] = monotone_adjusted
    adjusted[finite_mask] = restored
    return adjusted


def compute_spearman_matrices(
    merged_df: pd.DataFrame,
    soil_columns: Sequence[str],
    indicator_columns: Sequence[str],
    minimum_pairs: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Calculate rho, raw p, FDR p, pair-count matrices, and long results."""
    if minimum_pairs < 3:
        raise ValueError("minimum_pairs must be at least 3.")

    rho_matrix = pd.DataFrame(index=soil_columns, columns=indicator_columns, dtype=float)
    p_matrix = pd.DataFrame(index=soil_columns, columns=indicator_columns, dtype=float)
    n_matrix = pd.DataFrame(index=soil_columns, columns=indicator_columns, dtype="Int64")
    rows: list[dict[str, Any]] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConstantInputWarning)
        for soil in soil_columns:
            for indicator in indicator_columns:
                paired = merged_df[[soil, indicator]].dropna()
                n_pairs = int(len(paired))
                rho = float("nan")
                p_value = float("nan")
                if (
                    n_pairs >= minimum_pairs
                    and paired[soil].nunique(dropna=True) >= 2
                    and paired[indicator].nunique(dropna=True) >= 2
                ):
                    result = spearmanr(paired[soil], paired[indicator])
                    rho = float(result.statistic)
                    p_value = float(result.pvalue)

                rho_matrix.loc[soil, indicator] = rho
                p_matrix.loc[soil, indicator] = p_value
                n_matrix.loc[soil, indicator] = n_pairs
                rows.append(
                    {
                        "soil_property_code": soil,
                        "soil_property": SOIL_FULL_NAMES.get(soil, soil),
                        "curve_indicator_code": indicator,
                        "curve_indicator": INDICATOR_FULL_NAMES.get(indicator, indicator),
                        "n_postal_codes": n_pairs,
                        "spearman_rho": rho,
                        "p_value": p_value,
                    }
                )

    long_df = pd.DataFrame(rows)
    long_df["p_value_fdr_bh"] = benjamini_hochberg(
        long_df["p_value"].to_numpy(dtype=float)
    )

    fdr_matrix = long_df.pivot(
        index="soil_property_code",
        columns="curve_indicator_code",
        values="p_value_fdr_bh",
    ).reindex(index=soil_columns, columns=indicator_columns)

    return rho_matrix, p_matrix, fdr_matrix, n_matrix, long_df


def significance_symbol(p_value: float) -> str:
    if not np.isfinite(p_value):
        return ""
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    if p_value < 0.10:
        return "†"
    return ""


def plot_heatmap(
    rho_matrix: pd.DataFrame,
    p_matrix: pd.DataFrame,
    fdr_matrix: pd.DataFrame,
    *,
    stage_settings: StageSettings,
    significance_source: str,
    mr_threshold: float,
    focus_low: float,
    focus_high: float,
    output_path: Path,
    dpi: int,
) -> None:
    """Create the publication heatmap of soil-response associations."""
    soil_columns = rho_matrix.index.tolist()
    indicator_columns = rho_matrix.columns.tolist()

    soil_labels = [SOIL_FULL_NAMES.get(column, column) for column in soil_columns]
    indicator_labels = [
        INDICATOR_FULL_NAMES.get(column, column) for column in indicator_columns
    ]

    figure_width = max(8.0, 2.15 * len(indicator_columns) + 2.6)
    figure_height = max(6.0, 0.62 * len(soil_columns) + 2.7)

    cmap = LinearSegmentedColormap.from_list(
        "association_blue_white_red",
        ["#2166AC", "#FFFFFF", "#B2182B"],
    )
    cmap.set_bad("#F2F2F2")

    values = rho_matrix.to_numpy(dtype=float)
    masked_values = np.ma.masked_invalid(values)

    fig, ax = plt.subplots(figsize=(figure_width, figure_height))
    image = ax.imshow(masked_values, cmap=cmap, vmin=-1.0, vmax=1.0, aspect="auto")

    ax.set_xticks(np.arange(len(indicator_columns)))
    ax.set_xticklabels(indicator_labels, rotation=28, ha="right", fontsize=10)
    ax.set_yticks(np.arange(len(soil_columns)))
    ax.set_yticklabels(soil_labels, fontsize=10)

    significance_matrix: pd.DataFrame | None
    if significance_source == "raw":
        significance_matrix = p_matrix
    elif significance_source == "fdr":
        significance_matrix = fdr_matrix
    else:
        significance_matrix = None

    for row_index in range(len(soil_columns)):
        for column_index in range(len(indicator_columns)):
            rho = rho_matrix.iloc[row_index, column_index]
            if not np.isfinite(rho):
                label = "NA"
                text_color = "#666666"
            else:
                symbol = ""
                if significance_matrix is not None:
                    symbol = significance_symbol(
                        float(significance_matrix.iloc[row_index, column_index])
                    )
                label = f"{rho:.2f}{symbol}"
                text_color = "white" if abs(rho) >= 0.60 else "black"

            ax.text(
                column_index,
                row_index,
                label,
                ha="center",
                va="center",
                fontsize=9,
                color=text_color,
            )

    ax.set_xticks(np.arange(-0.5, len(indicator_columns), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(soil_columns), 1), minor=True)
    ax.grid(which="minor", color="#BDBDBD", linestyle="-", linewidth=0.6, alpha=0.65)
    ax.tick_params(which="minor", bottom=False, left=False)

    ax.set_title(
        "Associations between Soil Properties and "
        f"{stage_settings.long_display} Response-Curve Indicators",
        fontsize=14,
        pad=14,
    )

    colorbar = fig.colorbar(image, ax=ax, shrink=0.90, pad=0.025)
    colorbar.set_label(r"Spearman $\rho$", fontsize=11)
    colorbar.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])

    if significance_source == "raw":
        significance_note = "Symbols use raw two-sided Spearman p-values"
    elif significance_source == "fdr":
        significance_note = "Symbols use Benjamini–Hochberg-adjusted p-values"
    else:
        significance_note = "No significance symbols displayed"

    fig.text(
        0.01,
        0.01,
        (
            f"Effective range: marginal return > {mr_threshold:g} t/ac per mm "
            f"within {focus_low:g} to {focus_high:g} mm. "
            f"{significance_note}; ** p<0.01, * p<0.05, † p<0.10."
        ),
        ha="left",
        va="bottom",
        fontsize=8.8,
    )

    fig.tight_layout(rect=(0.0, 0.055, 1.0, 1.0))
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def dataframe_to_json_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a DataFrame to JSON-safe records, replacing NaN with null."""
    return json.loads(df.to_json(orient="records"))


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)

    stage_defaults = STAGE_SETTINGS[args.stage]
    focus_low = (
        stage_defaults.focus_low_mm if args.focus_low is None else args.focus_low
    )
    focus_high = (
        stage_defaults.focus_high_mm if args.focus_high is None else args.focus_high
    )
    mr_threshold = (
        stage_defaults.marginal_return_threshold
        if args.mr_threshold is None
        else args.mr_threshold
    )
    severe_treatment = (
        stage_defaults.severe_treatment_mm
        if args.severe_treatment is None
        else args.severe_treatment
    )
    moderate_treatment = (
        stage_defaults.moderate_treatment_mm
        if args.moderate_treatment is None
        else args.moderate_treatment
    )

    data_path, curve_path, outputs = resolve_paths(args)
    outputs.output_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Stage: %s (%s)", args.stage, stage_defaults.long_display)
    LOGGER.info("Merged dataset: %s", data_path)
    LOGGER.info("Smoothed curves: %s", curve_path)
    LOGGER.info("Output directory: %s", outputs.output_dir)

    data_df, curve_df = load_inputs(data_path, curve_path, args)
    postal_soil, varying_soil_columns = aggregate_postal_soil(
        data_df, args.soil_columns
    )

    indicators = compute_curve_indicators(
        curve_df,
        t_column=args.t_column,
        yield_column=args.yield_column,
        marginal_return_column=args.marginal_return_column,
        focus_low=focus_low,
        focus_high=focus_high,
        mr_threshold=mr_threshold,
        severe_treatment=severe_treatment,
        moderate_treatment=moderate_treatment,
        include_yield_gain=args.include_yield_gain,
        supported_only=args.supported_only,
    )

    merged = postal_soil.merge(
        indicators,
        on=POSTAL_COLUMN,
        how="inner",
        validate="one_to_one",
    )
    if merged.empty:
        raise ValueError(
            "No postal codes were shared between the merged dataset and curve file."
        )

    soil_postals = set(postal_soil[POSTAL_COLUMN])
    curve_postals = set(indicators[POSTAL_COLUMN])
    only_in_soil = sorted(soil_postals - curve_postals)
    only_in_curves = sorted(curve_postals - soil_postals)
    if only_in_soil:
        LOGGER.warning("Postal codes without curves: %s", only_in_soil)
    if only_in_curves:
        LOGGER.warning("Curve postal codes without soil data: %s", only_in_curves)

    indicator_columns = [
        "effective_range_width_mm",
        "average_marginal_return_effective",
        "maximum_predicted_yield_t_ac",
    ]
    if args.include_yield_gain:
        indicator_columns.append("yield_gain_severe_to_moderate_t_ac")

    rho_matrix, p_matrix, fdr_matrix, n_matrix, long_df = (
        compute_spearman_matrices(
            merged,
            args.soil_columns,
            indicator_columns,
            args.minimum_pairs,
        )
    )

    indicators.to_csv(outputs.indicator_csv, index=False)
    merged.to_csv(outputs.merged_csv, index=False)
    rho_matrix.rename_axis("soil_property_code").to_csv(outputs.rho_csv)
    p_matrix.rename_axis("soil_property_code").to_csv(outputs.p_csv)
    fdr_matrix.rename_axis("soil_property_code").to_csv(outputs.fdr_csv)
    n_matrix.rename_axis("soil_property_code").to_csv(outputs.pair_count_csv)
    long_df.to_csv(outputs.long_csv, index=False)

    plot_heatmap(
        rho_matrix,
        p_matrix,
        fdr_matrix,
        stage_settings=stage_defaults,
        significance_source=args.significance_source,
        mr_threshold=mr_threshold,
        focus_low=focus_low,
        focus_high=focus_high,
        output_path=outputs.heatmap_png,
        dpi=args.dpi,
    )

    report = {
        "script": "soil_heterogeneity_analysis.py",
        "script_version": "1.0.0",
        "stage": args.stage,
        "stage_display": stage_defaults.short_display,
        "stage_long_display": stage_defaults.long_display,
        "inputs": {
            "merged_dataset": str(data_path),
            "smoothed_curve_file": str(curve_path),
        },
        "columns": {
            "postal": args.postal_column,
            "curve_postal": args.curve_postal_column,
            "treatment_grid": args.t_column,
            "smoothed_yield": args.yield_column,
            "marginal_return": args.marginal_return_column,
            "soil_properties": list(args.soil_columns),
            "curve_indicators": indicator_columns,
        },
        "indicator_settings": {
            "focus_low_mm": float(focus_low),
            "focus_high_mm": float(focus_high),
            "marginal_return_threshold_t_ac_per_mm": float(mr_threshold),
            "severe_treatment_mm": float(severe_treatment),
            "moderate_treatment_mm": float(moderate_treatment),
            "include_yield_gain": bool(args.include_yield_gain),
            "supported_only": bool(args.supported_only),
            "effective_range_definition": (
                "max(t) - min(t) among grid points inside the focus interval "
                "where marginal return exceeds the threshold"
            ),
            "yield_at_target_method": "linear interpolation on smoothed postal curve",
        },
        "association_settings": {
            "method": "Spearman rank correlation",
            "minimum_complete_pairs": int(args.minimum_pairs),
            "p_value_sidedness": "two-sided",
            "fdr_method": "Benjamini-Hochberg across all plotted associations",
            "heatmap_significance_source": args.significance_source,
        },
        "sample_counts": {
            "merged_dataset_rows": int(len(data_df)),
            "curve_rows": int(len(curve_df)),
            "soil_postal_codes": int(postal_soil[POSTAL_COLUMN].nunique()),
            "curve_postal_codes": int(indicators[POSTAL_COLUMN].nunique()),
            "matched_postal_codes": int(merged[POSTAL_COLUMN].nunique()),
        },
        "schema_diagnostics": {
            "soil_columns_varying_within_postal_code": varying_soil_columns,
            "postal_codes_only_in_soil_data": only_in_soil,
            "postal_codes_only_in_curve_data": only_in_curves,
        },
        "outputs": {field: str(value) for field, value in asdict(outputs).items()},
        "associations": dataframe_to_json_records(long_df),
    }
    with outputs.report_json.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    LOGGER.info("Matched postal codes: %d", merged[POSTAL_COLUMN].nunique())
    LOGGER.info("Saved indicator table: %s", outputs.indicator_csv)
    LOGGER.info("Saved association heatmap: %s", outputs.heatmap_png)
    LOGGER.info("Saved report: %s", outputs.report_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
