#!/usr/bin/env python3
"""
positivity_diagnostics_trimming.py
=================================

PURPOSE
-------
For one seasonal water-deficit/excess treatment (SS, MS, or LS), this script:

1. Reads the merged study dataset.
2. Reads the season-specific final adjustment table exported by
   ``causal_design_adjustment.py``.
3. Fits an out-of-sample CatBoost treatment model using stratified cross-fitting.
4. Fits a Gaussian kernel density estimate (KDE) to the out-of-sample treatment
   residuals and evaluates the generalized propensity score (GPS) at each
   observation's realized treatment.
5. Integrates the residual KDE over contiguous treatment intervals to calculate
   own-bin and local-neighborhood support probabilities.
6. Trims observations that fail either support threshold.
7. Refits the out-of-sample treatment model and residual KDE on the retained
   sample for the before/after GPS diagnostic plot.
8. Exports only the outputs needed by the study and the next S-learner step.

The selected season automatically controls the treatment name, adjustment-set
input path, output directory, plot labels, and output filenames:

    SS -> treatment ``SS Water Def Excess``
          Z input ``outputs/causal_design/SS/SS_final_Z.csv``

    MS -> treatment ``MS Water Def Excess``
          Z input ``outputs/causal_design/MS/MS_final_Z.csv``

    LS -> treatment ``LS Water Def Excess``
          Z input ``outputs/causal_design/LS/LS_final_Z.csv``


EXPECTED INPUTS
---------------
A. Merged study dataset (default)

    data_path/merged_yield_climate_soil.csv

Required columns:

    PostalCode                         observation identifier
    Year                               observation year
    Yield t/ac                         outcome
    {SEASON} Water Def Excess          selected continuous treatment
    every variable listed in the final-Z table

B. Final adjustment table from ``causal_design_adjustment.py`` (default)

    outputs/causal_design/{SEASON}/{SEASON}_final_Z.csv

Expected columns:

    controls                           selected backdoor-adjustment variables
    outcome causes                     eligible prognostic covariates

The union of these columns is used as Z. Treatment and outcome columns are
excluded automatically if they appear in the table.

STUDY OUTPUTS
-------------
For ``--season MS``, the default output directory is
``outputs/positivity/MS/`` and contains:

    MS_trimmed_slearner_payload.csv
        PostalCode, Year, Z variables, treatment, and outcome for retained rows.

    MS_gps_distribution_before_after.png
        Side-by-side GPS boxplots by the same full-sample treatment deciles,
        before and after trimming, with a shared y-axis.

    MS_retention_by_decile.csv
        Number and percentage of observations retained in each original
        treatment decile.

    MS_positivity_summary.json
        Compact reproducibility record containing thresholds, interval and
        decile edges, sample counts, treatment-model diagnostics, software
        versions, and output paths. It contains no row-level GPS or weights.


-----------------------------------------
TRIMMING RULE
-------------
Let ``p_ij`` be the estimated conditional probability that observation i would
receive treatment in interval j. For the interval containing the realized
observed treatment, own-bin support is

    p_i_own = p_i,j(i)

and local support is the sum over that interval and its immediate neighbors:

    p_i_local = sum_j p_ij,  j in {j(i)-1, j(i), j(i)+1}.

An observation is retained only when

    p_i_own   >= tau_own
    p_i_local >= tau_local.

By default, each threshold is the larger of its empirical fifth percentile and
an absolute lower bound:

    tau_own   = max(Q_0.05(p_own),   0.005)
    tau_local = max(Q_0.05(p_local), 0.020).

The treatment intervals use the Freedman-Diaconis rule, matching the structure
of the original study code. Treatment deciles are used for cross-fitting
stratification and the diagnostic figure; they are not the trimming intervals.

EXAMPLES
--------
Run the mid-season analysis using publication-safe default paths:

    python positivity_diagnostics_trimming.py --season MS

Switch season without editing paths or treatment names:

    python positivity_diagnostics_trimming.py --season SS
    python positivity_diagnostics_trimming.py --season LS

Use explicit paths:

    python positivity_diagnostics_trimming.py \
        --season MS \
        --data data_path/merged_yield_climate_soil.csv \
        --z-path outputs/causal_design/MS/MS_final_Z.csv \
        --output-root outputs/positivity

DEPENDENCIES
------------
    pip install pandas numpy matplotlib scikit-learn catboost
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import logging
import math
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KernelDensity
from sklearn.metrics import mean_absolute_error, mean_squared_error

LOGGER = logging.getLogger("positivity")

VALID_SEASONS = ("SS", "MS", "LS")
OUTCOME_DEFAULT = "Yield t/ac"
ID_COLUMNS_DEFAULT = ("PostalCode", "Year")

DATA_DEFAULT = Path("data_path/merged_yield_climate_soil.csv")
Z_PATH_TEMPLATE_DEFAULT = Path(
    "outputs/causal_design/{season}/{season}_final_Z.csv"
)
OUTPUT_ROOT_DEFAULT = Path("outputs/positivity")

# Keep aliases identical to the upstream causal-design script so the two steps
# share one canonical schema.
COLUMN_ALIASES: dict[str, str] = {
    "AWCmm": "AWC",
    "AWC mm": "AWC",
    "Yield_t/ac": "Yield t/ac",
    "Last_yield": "Lag Yield",
    "Moving_Avg": "Moving Avg",
}

EPSILON = np.finfo(float).eps


@dataclass(frozen=True)
class PipelineConfig:
    season: str
    treatment: str
    outcome: str
    data_path: str
    z_path: str
    output_dir: str
    n_deciles: int
    n_folds: int
    seed: int
    iterations: int
    depth: int
    learning_rate: float
    l2_leaf_reg: float
    integration_points: int
    threshold_quantile: float
    own_support_floor: float
    local_support_floor: float


@dataclass(frozen=True)
class TreatmentModelResult:
    predictions: np.ndarray
    residuals: np.ndarray
    gps: np.ndarray
    kde: KernelDensity
    kde_bandwidth: float
    rmse: float
    mae: float
    n_folds_used: int


def normalize_label(value: object) -> str:
    """Normalize labels for punctuation- and case-insensitive matching."""
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().casefold())


def slugify(value: str) -> str:
    """Create a stable filename fragment."""
    slug = re.sub(r"[^A-Za-z0-9]+", "_", str(value).strip()).strip("_")
    return slug or "output"


def unique_preserve_order(values: Iterable[str]) -> list[str]:
    """Return unique, nonblank strings while preserving first occurrence."""
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        cleaned = str(value).strip()
        if not cleaned or cleaned.casefold() == "nan" or cleaned in seen:
            continue
        seen.add(cleaned)
        result.append(cleaned)
    return result


def resolve_template_path(template: str | Path, season: str) -> Path:
    """Resolve a season-aware path template."""
    return Path(str(template).format(season=season, SEASON=season))


def read_csv_robust(path: Path) -> pd.DataFrame:
    """Read a CSV using common encodings and return a clear error on failure."""
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    errors: list[str] = []
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError as exc:
            errors.append(f"{encoding}: {exc}")
    raise UnicodeError(f"Could not decode {path}. Attempts: {' | '.join(errors)}")


def find_column(df: pd.DataFrame, candidates: Sequence[str]) -> str | None:
    """Find a column using case- and punctuation-insensitive matching."""
    lookup = {normalize_label(column): column for column in df.columns}
    for candidate in candidates:
        found = lookup.get(normalize_label(candidate))
        if found is not None:
            return found
    return None


def apply_alias(name: str) -> str:
    """Apply the shared explicit schema aliases."""
    cleaned = str(name).strip()
    return COLUMN_ALIASES.get(cleaned, cleaned)


def canonicalize_dataset_columns(data: pd.DataFrame) -> pd.DataFrame:
    """
    Rename known legacy columns to canonical names without silently overwriting.
    """
    result = data.copy()
    rename_map: dict[str, str] = {}
    for old, new in COLUMN_ALIASES.items():
        if old in result.columns and old != new:
            if new in result.columns:
                raise ValueError(
                    f"Dataset contains both legacy column {old!r} and canonical "
                    f"column {new!r}. Resolve the duplicate before running."
                )
            rename_map[old] = new
    result = result.rename(columns=rename_map)
    result.columns = [str(column).strip() for column in result.columns]
    return result


def split_variable_cells(series: pd.Series) -> list[str]:
    """
    Parse a final-Z column robustly.

    The upstream script writes one variable per cell. This parser also accepts
    comma-, semicolon-, pipe-, or bracket-separated cells to make publication
    reuse tolerant to manually formatted copies.
    """
    variables: list[str] = []
    for value in series.dropna().astype(str):
        cleaned = re.sub(r"[\[\]\{\}]", "", value)
        parts = re.split(r"[,;|]", cleaned)
        for part in parts:
            candidate = part.strip().strip("'\"")
            if candidate:
                variables.append(apply_alias(candidate))
    return unique_preserve_order(variables)


def load_final_z(path: Path, treatment: str, outcome: str) -> tuple[list[str], dict[str, list[str]]]:
    """Load the union of controls and outcome causes from the upstream output."""
    table = read_csv_robust(path)
    table.columns = [str(column).strip() for column in table.columns]

    controls_col = find_column(table, ("controls", "control"))
    outcome_col = find_column(
        table,
        ("outcome causes", "outcome_causes", "outcome cause", "prognostic covariates"),
    )
    if controls_col is None and outcome_col is None:
        raise ValueError(
            f"{path} must contain 'controls' and/or 'outcome causes'. "
            f"Found columns: {list(table.columns)}"
        )

    controls = split_variable_cells(table[controls_col]) if controls_col else []
    outcome_causes = split_variable_cells(table[outcome_col]) if outcome_col else []
    excluded = {treatment, outcome}
    controls = [variable for variable in controls if variable not in excluded]
    outcome_causes = [variable for variable in outcome_causes if variable not in excluded]
    z_variables = unique_preserve_order([*controls, *outcome_causes])

    if not z_variables:
        raise ValueError(f"No usable Z variables were found in {path}.")

    return z_variables, {
        "controls": controls,
        "outcome_causes": outcome_causes,
    }


def validate_and_prepare_data(
    raw: pd.DataFrame,
    z_variables: Sequence[str],
    treatment: str,
    outcome: str,
    id_columns: Sequence[str],
) -> tuple[pd.DataFrame, dict[str, object]]:
    """
    Select the S-learner payload columns and retain complete numeric rows.

    The study variables are numeric. Rows with missing/non-numeric values in Z,
    treatment, or outcome are removed once at the beginning so the same analysis
    population is used for cross-fitting, trimming, and downstream modelling.
    """
    data = canonicalize_dataset_columns(raw)
    required = unique_preserve_order([*id_columns, *z_variables, treatment, outcome])
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise KeyError(
            "Required columns missing from the merged study dataset: "
            + ", ".join(missing)
        )

    payload = data.loc[:, required].copy()
    numeric_columns = unique_preserve_order([*z_variables, treatment, outcome])
    for column in numeric_columns:
        payload[column] = pd.to_numeric(payload[column], errors="coerce")
    payload = payload.replace([np.inf, -np.inf], np.nan)

    missing_counts = payload[numeric_columns].isna().sum()
    complete = payload.dropna(subset=numeric_columns).copy()
    complete = complete.reset_index(drop=True)

    if complete.empty:
        raise ValueError("No complete observations remain after numeric validation.")
    if complete[treatment].nunique() < 10:
        raise ValueError(
            f"Treatment {treatment!r} has fewer than 10 unique values; "
            "decile-based diagnostics are not supported."
        )

    constant_covariates = [
        column for column in z_variables if complete[column].nunique(dropna=True) <= 1
    ]
    if constant_covariates:
        raise ValueError(
            "The treatment model cannot use constant Z variables: "
            + ", ".join(constant_covariates)
        )

    diagnostics: dict[str, object] = {
        "input_rows": int(len(payload)),
        "analysis_rows": int(len(complete)),
        "rows_removed_for_missing_or_non_numeric_values": int(len(payload) - len(complete)),
        "missing_or_non_numeric_counts": {
            column: int(count) for column, count in missing_counts.items() if count > 0
        },
        "z_variable_count": int(len(z_variables)),
    }
    return complete, diagnostics


def diagnose_deterministic_treatment(
    data: pd.DataFrame,
    season: str,
    treatment: str,
    z_variables: Sequence[str],
) -> dict[str, object]:
    """
    Report whether treatment is deterministically reconstructed by Z components.

    The diagnostic is intentionally non-destructive: variables are never
    removed silently. A near-zero reconstruction error warns readers that the
    conditional treatment distribution may become nearly degenerate when both
    seasonal rainfall and ETc are included in Z.
    """
    rain = f"{season} Acc Rain"
    etc = f"{season} Acc ETc"
    components_in_z = rain in z_variables and etc in z_variables
    result: dict[str, object] = {
        "formula_checked": f"{treatment} = {rain} - {etc}",
        "rain_and_etc_both_in_z": components_in_z,
        "exact_or_near_exact": False,
        "max_absolute_reconstruction_error": None,
    }
    if all(column in data.columns for column in (treatment, rain, etc)):
        error = data[treatment] - (data[rain] - data[etc])
        max_error = float(np.max(np.abs(error.to_numpy(dtype=float))))
        scale = max(float(np.max(np.abs(data[treatment].to_numpy(dtype=float)))), 1.0)
        exact = max_error <= max(1e-6, 1e-8 * scale)
        result["max_absolute_reconstruction_error"] = max_error
        result["exact_or_near_exact"] = exact
        if components_in_z and exact:
            LOGGER.warning(
                "%s is exactly reconstructed by %s and %s, and both components "
                "are included in Z. This can make f(T|Z) nearly degenerate. "
                "The script reports the issue but does not alter the adjustment set.",
                treatment,
                rain,
                etc,
            )
    return result


def quantile_bin_edges(values: np.ndarray, n_bins: int) -> np.ndarray:
    """Return strictly increasing full-sample quantile edges."""
    values = np.asarray(values, dtype=float)
    edges = np.quantile(values, np.linspace(0.0, 1.0, n_bins + 1))
    edges = np.unique(edges)
    if len(edges) < n_bins + 1:
        raise ValueError(
            f"Could construct only {len(edges) - 1} distinct quantile bins from "
            f"the requested {n_bins}. The treatment contains too many ties."
        )
    edges[0] = np.nextafter(edges[0], -np.inf)
    edges[-1] = np.nextafter(edges[-1], np.inf)
    return edges


def assign_bins(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Assign each value to a zero-based interval index."""
    values = np.asarray(values, dtype=float)
    indices = np.searchsorted(edges, values, side="right") - 1
    indices[values == edges[-1]] = len(edges) - 2
    return np.clip(indices, 0, len(edges) - 2).astype(int)


def choose_n_splits(strata: np.ndarray, requested: int) -> int:
    """Choose the largest valid stratified-fold count up to the request."""
    counts = pd.Series(strata).value_counts()
    if counts.empty:
        raise ValueError("No strata are available for cross-fitting.")
    n_splits = int(min(requested, counts.min()))
    if n_splits < 2:
        raise ValueError(
            "At least two observations are required in every treatment stratum "
            "for stratified cross-fitting."
        )
    return n_splits


def balanced_stratum_weights(strata: np.ndarray) -> np.ndarray:
    """Return inverse-frequency weights normalized to mean one."""
    strata = np.asarray(strata, dtype=int)
    counts = pd.Series(strata).value_counts()
    n = len(strata)
    n_groups = len(counts)
    weights = np.asarray(
        [n / (n_groups * counts.loc[group]) for group in strata], dtype=float
    )
    return weights / weights.mean()


def scott_bandwidth(residuals: np.ndarray) -> float:
    """Scott/Silverman one-dimensional Gaussian KDE bandwidth."""
    values = np.asarray(residuals, dtype=float).reshape(-1)
    n = max(len(values), 2)
    sigma = float(np.std(values, ddof=1))
    if not math.isfinite(sigma) or sigma <= EPSILON:
        span = float(np.ptp(values))
        sigma = span / 6.0 if span > EPSILON else 1.0
    bandwidth = 1.06 * sigma * n ** (-1.0 / 5.0)
    return max(float(bandwidth), 1e-6)


def fit_oof_treatment_model(
    X: pd.DataFrame,
    treatment: np.ndarray,
    strata: np.ndarray,
    *,
    n_folds: int,
    seed: int,
    iterations: int,
    depth: int,
    learning_rate: float,
    l2_leaf_reg: float,
) -> TreatmentModelResult:
    """Fit CatBoost in stratified folds and estimate GPS from OOF residuals."""
    treatment = np.asarray(treatment, dtype=float).reshape(-1)
    strata = np.asarray(strata, dtype=int).reshape(-1)
    folds_used = choose_n_splits(strata, n_folds)
    splitter = StratifiedKFold(
        n_splits=folds_used,
        shuffle=True,
        random_state=seed,
    )

    predictions = np.full(len(treatment), np.nan, dtype=float)
    for fold_number, (train_index, test_index) in enumerate(
        splitter.split(X, strata), start=1
    ):
        X_train = X.iloc[train_index]
        X_test = X.iloc[test_index]
        t_train = treatment[train_index]
        fold_strata = strata[train_index]
        sample_weights = balanced_stratum_weights(fold_strata)

        model = CatBoostRegressor(
            iterations=iterations,
            depth=depth,
            learning_rate=learning_rate,
            loss_function="RMSE",
            l2_leaf_reg=l2_leaf_reg,
            min_data_in_leaf=max(1, round(len(train_index) * 0.01)),
            random_seed=seed + fold_number,
            verbose=False,
            allow_writing_files=False,
            thread_count=-1,
        )
        model.fit(X_train, t_train, sample_weight=sample_weights)
        predictions[test_index] = model.predict(X_test)

    if np.isnan(predictions).any():
        raise RuntimeError("Cross-fitting did not produce a prediction for every row.")

    residuals = treatment - predictions
    bandwidth = scott_bandwidth(residuals)
    kde = KernelDensity(kernel="gaussian", bandwidth=bandwidth)
    kde.fit(residuals.reshape(-1, 1))
    gps = np.exp(kde.score_samples(residuals.reshape(-1, 1)))

    return TreatmentModelResult(
        predictions=predictions,
        residuals=residuals,
        gps=gps,
        kde=kde,
        kde_bandwidth=bandwidth,
        rmse=float(np.sqrt(mean_squared_error(treatment, predictions))),
        mae=float(mean_absolute_error(treatment, predictions)),
        n_folds_used=folds_used,
    )


def freedman_diaconis_edges(values: np.ndarray) -> np.ndarray:
    """Construct contiguous treatment intervals using the FD histogram rule."""
    values = np.asarray(values, dtype=float)
    edges = np.histogram_bin_edges(values, bins="fd")
    if len(edges) < 3:
        edges = np.linspace(values.min(), values.max(), 3)
    edges = np.unique(edges.astype(float))
    if len(edges) < 3:
        raise ValueError("Could not construct at least two treatment intervals.")
    edges[0] = np.nextafter(edges[0], -np.inf)
    edges[-1] = np.nextafter(edges[-1], np.inf)
    return edges


def interval_probabilities(
    predictions: np.ndarray,
    kde: KernelDensity,
    interval_edges: np.ndarray,
    integration_points: int,
) -> np.ndarray:
    """
    Compute p_ij = integral_a^b f_E(t - prediction_i) dt for all rows/bins.
    """
    predictions = np.asarray(predictions, dtype=float).reshape(-1)
    n_rows = len(predictions)
    n_intervals = len(interval_edges) - 1
    probabilities = np.zeros((n_rows, n_intervals), dtype=float)
    unit_grid = np.linspace(0.0, 1.0, integration_points)

    for interval_index, (lower_edge, upper_edge) in enumerate(
        zip(interval_edges[:-1], interval_edges[1:])
    ):
        residual_lower = lower_edge - predictions
        residual_upper = upper_edge - predictions
        evaluation_grid = residual_lower[:, None] + (
            residual_upper - residual_lower
        )[:, None] * unit_grid[None, :]
        density = np.exp(
            kde.score_samples(evaluation_grid.reshape(-1, 1))
        ).reshape(n_rows, integration_points)
        probabilities[:, interval_index] = np.trapezoid(
            density,
            evaluation_grid,
            axis=1,
        )

    # Numerical integration can produce tiny negative values at machine precision.
    return np.clip(probabilities, 0.0, 1.0)


def compute_support(
    treatment: np.ndarray,
    probabilities: np.ndarray,
    interval_edges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate own-bin and ±1-neighbor local support probabilities."""
    own_indices = assign_bins(treatment, interval_edges)
    row_indices = np.arange(len(treatment))
    own_support = probabilities[row_indices, own_indices]

    local_support = np.zeros(len(treatment), dtype=float)
    for row_index, interval_index in enumerate(own_indices):
        lower = max(0, interval_index - 1)
        upper = min(probabilities.shape[1], interval_index + 2)
        local_support[row_index] = probabilities[row_index, lower:upper].sum()

    return own_indices, own_support, local_support


def calculate_thresholds(
    own_support: np.ndarray,
    local_support: np.ndarray,
    *,
    quantile: float,
    own_floor: float,
    local_floor: float,
) -> tuple[float, float]:
    """Calculate the study's global data-adaptive support thresholds."""
    tau_own = max(float(np.quantile(own_support, quantile)), own_floor)
    tau_local = max(float(np.quantile(local_support, quantile)), local_floor)
    return tau_own, tau_local


def boxplot_groups(
    treatment: np.ndarray,
    gps: np.ndarray,
    decile_edges: np.ndarray,
) -> list[np.ndarray]:
    """Return GPS arrays grouped by the original full-sample decile edges."""
    deciles = assign_bins(treatment, decile_edges)
    groups: list[np.ndarray] = []
    for decile in range(len(decile_edges) - 1):
        values = np.asarray(gps[deciles == decile], dtype=float)
        groups.append(values)
    return groups


def plot_gps_before_after(
    treatment_full: np.ndarray,
    gps_full: np.ndarray,
    treatment_trimmed: np.ndarray,
    gps_trimmed: np.ndarray,
    *,
    decile_edges: np.ndarray,
    treatment_name: str,
    output_path: Path,
) -> None:
    """Create the study's shared-y before/after GPS boxplot."""
    full_groups = boxplot_groups(treatment_full, gps_full, decile_edges)
    trimmed_groups = boxplot_groups(treatment_trimmed, gps_trimmed, decile_edges)
    n_deciles = len(decile_edges) - 1
    positions = np.arange(1, n_deciles + 1)

    all_gps = np.concatenate([gps_full, gps_trimmed])
    y_min = float(np.nanmin(all_gps))
    y_max = float(np.nanmax(all_gps))
    span = max(y_max - y_min, EPSILON)
    y_limits = (max(0.0, y_min - 0.03 * span), y_max + 0.03 * span)

    fig, axes = plt.subplots(1, 2, figsize=(18, 6), sharey=True)
    for ax, groups, panel_title in zip(
        axes,
        (full_groups, trimmed_groups),
        ("FULL", "TRIMMED"),
    ):
        nonempty_positions = [
            position for position, values in zip(positions, groups) if len(values) > 0
        ]
        nonempty_groups = [values for values in groups if len(values) > 0]
        ax.boxplot(
            nonempty_groups,
            positions=nonempty_positions,
            widths=0.70,
            showfliers=True,
            medianprops={"linewidth": 2.0},
            boxprops={"linewidth": 1.3},
            whiskerprops={"linewidth": 1.3},
            capprops={"linewidth": 1.3},
        )
        ax.set_title(panel_title, fontsize=16)
        ax.set_xlabel(f"{treatment_name} Decile (1–{n_deciles})", fontsize=12)
        ax.set_ylabel("GPS", fontsize=12)
        ax.set_xticks(positions)
        ax.set_xticklabels([str(value) for value in positions])
        ax.set_xlim(0.5, n_deciles + 0.5)
        ax.set_ylim(y_limits)
        ax.grid(True, axis="y", linestyle="--", alpha=0.45)
        ax.tick_params(axis="both", labelsize=11)

    fig.suptitle(
        f"GPS Distribution by {treatment_name} Decile — Shared y-axis",
        fontsize=17,
        y=0.98,
    )
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.13, top=0.84, wspace=0.05)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_retention_table(
    treatment_full: np.ndarray,
    treatment_trimmed: np.ndarray,
    decile_edges: np.ndarray,
) -> pd.DataFrame:
    """Summarize retention using the same full-sample treatment deciles."""
    full_deciles = assign_bins(treatment_full, decile_edges)
    trimmed_deciles = assign_bins(treatment_trimmed, decile_edges)
    records: list[dict[str, object]] = []

    for decile in range(len(decile_edges) - 1):
        before = int(np.sum(full_deciles == decile))
        after = int(np.sum(trimmed_deciles == decile))
        retained = 100.0 * after / before if before else np.nan
        records.append(
            {
                "treatment_decile": decile + 1,
                "interval_lower": float(decile_edges[decile]),
                "interval_upper": float(decile_edges[decile + 1]),
                "n_before": before,
                "n_after": after,
                "n_removed": before - after,
                "pct_retained": round(retained, 2) if math.isfinite(retained) else np.nan,
                "pct_removed": round(100.0 - retained, 2)
                if math.isfinite(retained)
                else np.nan,
            }
        )

    total_before = len(treatment_full)
    total_after = len(treatment_trimmed)
    total_retained = 100.0 * total_after / total_before
    records.append(
        {
            "treatment_decile": "ALL",
            "interval_lower": float(decile_edges[0]),
            "interval_upper": float(decile_edges[-1]),
            "n_before": total_before,
            "n_after": total_after,
            "n_removed": total_before - total_after,
            "pct_retained": round(total_retained, 2),
            "pct_removed": round(100.0 - total_retained, 2),
        }
    )
    return pd.DataFrame(records)


def package_version(distribution: str) -> str | None:
    """Return an installed package version without failing the analysis."""
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def write_json(path: Path, payload: dict[str, object]) -> None:
    """Write UTF-8 JSON with NumPy-safe scalar conversion already applied."""
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def run_pipeline(args: argparse.Namespace) -> dict[str, object]:
    """Execute the complete season-specific positivity pipeline."""
    season = args.season.upper()
    treatment = args.treatment or f"{season} Water Def Excess"
    outcome = args.outcome
    z_path = Path(args.z_path) if args.z_path else resolve_template_path(
        args.z_path_template, season
    )
    output_dir = Path(args.output_root) / season
    output_dir.mkdir(parents=True, exist_ok=True)

    config = PipelineConfig(
        season=season,
        treatment=treatment,
        outcome=outcome,
        data_path=str(Path(args.data)),
        z_path=str(z_path),
        output_dir=str(output_dir),
        n_deciles=args.n_deciles,
        n_folds=args.n_folds,
        seed=args.seed,
        iterations=args.iterations,
        depth=args.depth,
        learning_rate=args.learning_rate,
        l2_leaf_reg=args.l2_leaf_reg,
        integration_points=args.integration_points,
        threshold_quantile=args.threshold_quantile,
        own_support_floor=args.own_support_floor,
        local_support_floor=args.local_support_floor,
    )

    LOGGER.info("Season: %s", season)
    LOGGER.info("Treatment: %s", treatment)
    LOGGER.info("Study data: %s", config.data_path)
    LOGGER.info("Final Z input: %s", config.z_path)

    z_variables, z_sources = load_final_z(z_path, treatment, outcome)
    raw = read_csv_robust(Path(args.data))
    analysis_data, data_diagnostics = validate_and_prepare_data(
        raw,
        z_variables,
        treatment,
        outcome,
        ID_COLUMNS_DEFAULT,
    )

    deterministic_diagnostic = diagnose_deterministic_treatment(
        analysis_data, season, treatment, z_variables
    )

    X = analysis_data.loc[:, z_variables]
    treatment_full = analysis_data[treatment].to_numpy(dtype=float)
    decile_edges = quantile_bin_edges(treatment_full, args.n_deciles)
    full_strata = assign_bins(treatment_full, decile_edges)

    LOGGER.info(
        "Fitting full-sample OOF treatment model: %d rows, %d Z variables",
        len(analysis_data),
        len(z_variables),
    )
    full_model = fit_oof_treatment_model(
        X,
        treatment_full,
        full_strata,
        n_folds=args.n_folds,
        seed=args.seed,
        iterations=args.iterations,
        depth=args.depth,
        learning_rate=args.learning_rate,
        l2_leaf_reg=args.l2_leaf_reg,
    )

    interval_edges = freedman_diaconis_edges(treatment_full)
    probabilities = interval_probabilities(
        full_model.predictions,
        full_model.kde,
        interval_edges,
        args.integration_points,
    )
    _, own_support, local_support = compute_support(
        treatment_full,
        probabilities,
        interval_edges,
    )
    tau_own, tau_local = calculate_thresholds(
        own_support,
        local_support,
        quantile=args.threshold_quantile,
        own_floor=args.own_support_floor,
        local_floor=args.local_support_floor,
    )
    keep_mask = (own_support >= tau_own) & (local_support >= tau_local)
    trimmed_data = analysis_data.loc[keep_mask].copy().reset_index(drop=True)

    if len(trimmed_data) < 30:
        raise ValueError(
            f"Only {len(trimmed_data)} observations remain after trimming. "
            "Review the support thresholds before fitting the outcome model."
        )

    treatment_trimmed = trimmed_data[treatment].to_numpy(dtype=float)
    trimmed_strata = assign_bins(treatment_trimmed, decile_edges)
    LOGGER.info(
        "GPS trimming retained %d/%d rows (%.2f%%)",
        len(trimmed_data),
        len(analysis_data),
        100.0 * len(trimmed_data) / len(analysis_data),
    )
    LOGGER.info("tau_own=%.6f | tau_local=%.6f", tau_own, tau_local)

    trimmed_model = fit_oof_treatment_model(
        trimmed_data.loc[:, z_variables],
        treatment_trimmed,
        trimmed_strata,
        n_folds=args.n_folds,
        seed=args.seed,
        iterations=args.iterations,
        depth=args.depth,
        learning_rate=args.learning_rate,
        l2_leaf_reg=args.l2_leaf_reg,
    )

    prefix = season
    payload_path = output_dir / f"{prefix}_trimmed_slearner_payload.csv"
    plot_path = output_dir / f"{prefix}_gps_distribution_before_after.png"
    retention_path = output_dir / f"{prefix}_retention_by_decile.csv"
    summary_path = output_dir / f"{prefix}_positivity_summary.json"

    # The payload contains only identifiers, Z, treatment, and outcome. It never
    # includes any GPS, residual, prediction, probability, support, or weight.
    payload_columns = unique_preserve_order(
        [*ID_COLUMNS_DEFAULT, *z_variables, treatment, outcome]
    )
    trimmed_data.loc[:, payload_columns].to_csv(payload_path, index=False)

    plot_gps_before_after(
        treatment_full,
        full_model.gps,
        treatment_trimmed,
        trimmed_model.gps,
        decile_edges=decile_edges,
        treatment_name=treatment,
        output_path=plot_path,
    )

    retention = build_retention_table(
        treatment_full,
        treatment_trimmed,
        decile_edges,
    )
    retention.to_csv(retention_path, index=False)

    summary: dict[str, object] = {
        "config": asdict(config),
        "software": {
            "python": sys.version.split()[0],
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "scikit-learn": package_version("scikit-learn"),
            "catboost": package_version("catboost"),
        },
        "adjustment_variables": {
            "controls": z_sources["controls"],
            "outcome_causes": z_sources["outcome_causes"],
            "z_union": z_variables,
        },
        "data": data_diagnostics,
        "deterministic_treatment_diagnostic": deterministic_diagnostic,
        "trimming": {
            "interval_method": "Freedman-Diaconis",
            "interval_edges": [float(value) for value in interval_edges],
            "n_intervals": int(len(interval_edges) - 1),
            "threshold_quantile": float(args.threshold_quantile),
            "tau_own": float(tau_own),
            "tau_local": float(tau_local),
            "own_support_floor": float(args.own_support_floor),
            "local_support_floor": float(args.local_support_floor),
            "rows_before": int(len(analysis_data)),
            "rows_after": int(len(trimmed_data)),
            "rows_removed": int(len(analysis_data) - len(trimmed_data)),
            "percent_retained": float(100.0 * len(trimmed_data) / len(analysis_data)),
            "percent_removed": float(
                100.0 * (len(analysis_data) - len(trimmed_data)) / len(analysis_data)
            ),
        },
        "treatment_deciles": {
            "edges": [float(value) for value in decile_edges],
            "n_deciles": int(len(decile_edges) - 1),
        },
        "treatment_model_full": {
            "cross_folds_used": int(full_model.n_folds_used),
            "oof_rmse": float(full_model.rmse),
            "oof_mae": float(full_model.mae),
            "residual_kde_kernel": "gaussian",
            "residual_kde_bandwidth_rule": "Scott",
            "residual_kde_bandwidth": float(full_model.kde_bandwidth),
        },
        "treatment_model_trimmed": {
            "cross_folds_used": int(trimmed_model.n_folds_used),
            "oof_rmse": float(trimmed_model.rmse),
            "oof_mae": float(trimmed_model.mae),
            "residual_kde_kernel": "gaussian",
            "residual_kde_bandwidth_rule": "Scott",
            "residual_kde_bandwidth": float(trimmed_model.kde_bandwidth),
        },
        "outputs": {
            "trimmed_slearner_payload": str(payload_path),
            "gps_distribution_plot": str(plot_path),
            "retention_by_decile": str(retention_path),
            "summary": str(summary_path),
        },
    }
    write_json(summary_path, summary)

    LOGGER.info("Trimmed S-learner payload: %s", payload_path)
    LOGGER.info("GPS diagnostic plot: %s", plot_path)
    LOGGER.info("Retention table: %s", retention_path)
    LOGGER.info("Summary: %s", summary_path)
    return summary


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the command-line interface."""
    parser = argparse.ArgumentParser(
        description=(
            "Out-of-sample GPS positivity diagnostics and support-probability "
            "trimming for SS/MS/LS water deficit/excess treatments."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--season",
        required=True,
        type=str.upper,
        choices=VALID_SEASONS,
        help="Season controlling treatment, Z input path, labels, and filenames.",
    )
    parser.add_argument(
        "--data",
        default=str(DATA_DEFAULT),
        help="Merged yield-climate-soil dataset.",
    )
    parser.add_argument(
        "--z-path",
        default=None,
        help="Explicit final-Z CSV; overrides --z-path-template.",
    )
    parser.add_argument(
        "--z-path-template",
        default=str(Z_PATH_TEMPLATE_DEFAULT),
        help="Season-aware path exported by causal_design_adjustment.py.",
    )
    parser.add_argument(
        "--output-root",
        default=str(OUTPUT_ROOT_DEFAULT),
        help="Root output directory; the season is appended automatically.",
    )
    parser.add_argument(
        "--treatment",
        default=None,
        help="Optional treatment override; normally inferred from --season.",
    )
    parser.add_argument("--outcome", default=OUTCOME_DEFAULT)
    parser.add_argument("--n-deciles", type=int, default=10)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--l2-leaf-reg", type=float, default=3.0)
    parser.add_argument("--integration-points", type=int, default=100)
    parser.add_argument("--threshold-quantile", type=float, default=0.05)
    parser.add_argument("--own-support-floor", type=float, default=0.005)
    parser.add_argument("--local-support-floor", type=float, default=0.020)
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser


def validate_arguments(args: argparse.Namespace) -> None:
    """Reject invalid numerical settings before reading data."""
    if args.n_deciles < 2:
        raise ValueError("--n-deciles must be at least 2.")
    if args.n_folds < 2:
        raise ValueError("--n-folds must be at least 2.")
    if args.iterations < 1:
        raise ValueError("--iterations must be positive.")
    if args.depth < 1:
        raise ValueError("--depth must be positive.")
    if args.integration_points < 5:
        raise ValueError("--integration-points must be at least 5.")
    if not 0.0 <= args.threshold_quantile <= 1.0:
        raise ValueError("--threshold-quantile must be between 0 and 1.")
    if args.own_support_floor < 0 or args.local_support_floor < 0:
        raise ValueError("Support floors cannot be negative.")


def main() -> None:
    """Command-line entry point."""
    parser = build_argument_parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)s | %(message)s",
    )
    validate_arguments(args)
    run_pipeline(args)


if __name__ == "__main__":
    main()
