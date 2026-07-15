#!/usr/bin/env python3
"""
rf_placebo_refutation.py
========================
Publication-ready Random Forest placebo-refutation pipeline for the PEI
potato-yield study.

PURPOSE
-------
For one seasonal water-deficit/excess treatment (SS, MS, or LS), this script:

1. reads the final adjustment-variable table exported by
   ``causal_design_adjustment.py``;
2. reads the overlap-qualified S-learner training payload exported by
   ``positivity_diagnostics_trimming.py``;
3. restricts estimation to the 1982--2016 training period;
4. randomly permutes the treatment within each postal code, breaking the
   original row-level treatment--outcome association while preserving each
   postal code's treatment distribution and overall panel structure;
5. re-estimates the Random Forest S-learner using the placebo treatment;
6. obtains postal-group-aware out-of-fold predictions and residual bands; and
7. generates postal-code-level placebo dose-response curves on the exact
   treatment grid exported by ``s_learner_rf_estimation.py``.

The selected season controls the treatment and all season-specific paths:

    SS -> ``SS Water Def Excess``
    MS -> ``MS Water Def Excess``
    LS -> ``LS Water Def Excess``

DEFAULT INPUTS
--------------
Adjustment variables:
    outputs/causal_design/{SEASON}/{SEASON}_final_Z.csv

Overlap-qualified training payload:
    outputs/positivity/{SEASON}/{SEASON}_trimmed_slearner_payload.csv

Observed dose-response curves from the preceding S-learner step:
    outputs/s_learner_rf/{SEASON}/
        {SEASON}_rf_postal_dose_response_curves.csv

The observed curve file supplies the exact global treatment grid and expected
postal-code set. This prevents small grid discrepancies from affecting the
subsequent real-versus-placebo comparison.

DEFAULT EXECUTION
-----------------
    python rf_placebo_refutation.py --season MS

Switch season without editing this file:

    python rf_placebo_refutation.py --season SS
    python rf_placebo_refutation.py --season MS
    python rf_placebo_refutation.py --season LS

OUTPUTS
-------
For ``--season MS``, files are written to
``outputs/placebo_refutation/MS/``:

    MS_rf_placebo_postal_dose_response_curves.csv
    MS_rf_placebo_summary.json

The curve schema intentionally matches the observed curve export:

    PostalCode
    t
    yhat
    lwr
    upr
    supported_flag
    postal_t_support_low
    postal_t_support_high
    n_postal_training_observations

METHODOLOGICAL NOTES
--------------------
* The placebo permutation is performed separately within each postal code.
* The outcome and adjustment covariates are not shuffled.
* The Random Forest specification, group-aware validation design, residual
  bands, representative postal covariate profiles, and treatment grid mirror
  the observed S-learner analysis.
* Approximate curve bands are formed from the 2.5th and 97.5th percentiles of
  postal-group-aware out-of-fold residuals. They are diagnostic residual bands,
  not formal causal confidence intervals.
* Held-out test-set evaluation is intentionally omitted because this script is
  used to generate the placebo curves required for the refutation comparison.

DEPENDENCIES
------------
    pip install pandas numpy scikit-learn
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline


LOGGER = logging.getLogger("rf_placebo_refutation")

VALID_SEASONS = ("SS", "MS", "LS")
POSTAL_DEFAULT = "PostalCode"
YEAR_DEFAULT = "Year"
OUTCOME_DEFAULT = "Yield t/ac"

Z_ROOT_DEFAULT = Path("outputs/causal_design")
POSITIVITY_ROOT_DEFAULT = Path("outputs/positivity")
REAL_CURVES_ROOT_DEFAULT = Path("outputs/s_learner_rf")
OUTPUT_ROOT_DEFAULT = Path("outputs/placebo_refutation")

COLUMN_ALIASES: dict[str, str] = {
    "AWCmm": "AWC",
    "AWC mm": "AWC",
    "Yield_t/ac": "Yield t/ac",
    "Last_yield": "Lag Yield",
    "Moving_Avg": "Moving Avg",
}

RF_DEFAULTS: dict[str, Any] = {
    "n_estimators": 800,
    "max_depth": None,
    "min_samples_leaf": 2,
    "min_samples_split": 4,
    "max_features": "sqrt",
    "bootstrap": True,
    "n_jobs": -1,
    "random_state": 42,
}


def normalize_label(value: object) -> str:
    """Normalize a label for tolerant schema matching."""
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().casefold())


def unique_preserve_order(values: Iterable[str]) -> list[str]:
    """Return unique nonblank strings while preserving their first order."""
    output: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value).strip()
        if not text or text.casefold() == "nan" or text in seen:
            continue
        seen.add(text)
        output.append(text)
    return output


def standardize_postal_codes(series: pd.Series) -> pd.Series:
    """Standardize postal codes to uppercase without embedded spaces."""
    return (
        series.astype("string")
        .str.strip()
        .str.upper()
        .str.replace(r"\s+", "", regex=True)
    )


def read_table(path: Path) -> pd.DataFrame:
    """Read a CSV or Parquet table and strip surrounding column whitespace."""
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.casefold()
    if suffix == ".csv":
        frame = pd.read_csv(path)
    elif suffix in {".parquet", ".pq"}:
        frame = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported table format for {path}; use CSV or Parquet.")

    frame.columns = [str(column).strip() for column in frame.columns]
    return frame


def apply_column_aliases(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply explicit aliases without overwriting an existing canonical column."""
    rename_map = {
        old: new
        for old, new in COLUMN_ALIASES.items()
        if old in frame.columns and new not in frame.columns
    }
    return frame.rename(columns=rename_map)


def split_variable_cells(series: pd.Series) -> list[str]:
    """Parse one-variable-per-row or comma/semicolon-separated CSV cells."""
    values: list[str] = []
    for cell in series.dropna().astype(str):
        cleaned = re.sub(r"^[\[\(\{]|[\]\)\}]$", "", cell.strip())
        for piece in re.split(r"[,;]", cleaned):
            variable = piece.strip().strip("'\"")
            if variable:
                values.append(COLUMN_ALIASES.get(variable, variable))
    return unique_preserve_order(values)


def load_adjustment_variables(
    path: Path,
    *,
    treatment: str,
    outcome: str,
    postal_column: str,
    year_column: str,
) -> tuple[list[str], dict[str, list[str]]]:
    """Load the union of controls and prognostic outcome causes."""
    table = read_table(path)
    normalized = {normalize_label(column): column for column in table.columns}

    controls_column = next(
        (
            normalized[key]
            for key in ("controls", "control", "backdoor", "adjustment")
            if key in normalized
        ),
        None,
    )
    outcome_column = next(
        (
            normalized[key]
            for key in ("outcomecauses", "outcomecause", "prognosticcovariates")
            if key in normalized
        ),
        None,
    )
    single_z_column = next(
        (
            normalized[key]
            for key in ("z", "variables", "variable", "adjustmentset")
            if key in normalized
        ),
        None,
    )

    if controls_column is None and outcome_column is None and single_z_column is None:
        raise ValueError(
            f"{path} must contain 'controls' and/or 'outcome causes', or a "
            "single variable-list column such as 'Z'."
        )

    controls = split_variable_cells(table[controls_column]) if controls_column else []
    outcome_causes = split_variable_cells(table[outcome_column]) if outcome_column else []
    if single_z_column and not controls and not outcome_causes:
        controls = split_variable_cells(table[single_z_column])

    excluded = {treatment, outcome, postal_column, year_column}
    controls = [value for value in controls if value not in excluded]
    outcome_causes = [value for value in outcome_causes if value not in excluded]
    z_variables = unique_preserve_order([*controls, *outcome_causes])

    if not z_variables:
        raise ValueError(f"No adjustment variables were found in {path}.")

    return z_variables, {
        "controls": controls,
        "outcome_causes": outcome_causes,
    }


def validate_unique_keys(
    frame: pd.DataFrame,
    key_columns: Sequence[str],
    label: str,
) -> None:
    """Require one row per PostalCode x Year."""
    duplicated = frame.duplicated(list(key_columns), keep=False)
    if duplicated.any():
        examples = frame.loc[duplicated, list(key_columns)].head(10).to_dict("records")
        raise ValueError(
            f"{label} contains duplicated rows for {list(key_columns)}. "
            f"Examples: {examples}"
        )


def prepare_training_data(
    frame: pd.DataFrame,
    *,
    z_variables: Sequence[str],
    treatment: str,
    outcome: str,
    postal_column: str,
    year_column: str,
    start_year: int,
    end_year: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate, standardize, numerically coerce, and year-filter training data."""
    frame = apply_column_aliases(frame.copy())
    required = unique_preserve_order(
        [postal_column, year_column, *z_variables, treatment, outcome]
    )
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Training payload is missing required columns: {missing}")

    diagnostics: dict[str, Any] = {
        "rows_before_year_filter": int(len(frame)),
        "training_years": [int(start_year), int(end_year)],
    }

    frame[postal_column] = standardize_postal_codes(frame[postal_column])
    frame[year_column] = pd.to_numeric(frame[year_column], errors="coerce")
    frame = frame.loc[
        frame[year_column].between(start_year, end_year, inclusive="both")
    ].copy()
    diagnostics["rows_after_year_filter"] = int(len(frame))

    numeric_columns = unique_preserve_order([*z_variables, treatment, outcome])
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    n_before_drop = len(frame)
    frame = frame.dropna(
        subset=[postal_column, year_column, treatment, outcome]
    ).copy()
    diagnostics["rows_dropped_missing_identifier_treatment_or_outcome"] = int(
        n_before_drop - len(frame)
    )

    if frame.empty:
        raise ValueError("No training observations remain after filtering and validation.")

    frame[year_column] = frame[year_column].astype(int)
    validate_unique_keys(frame, [postal_column, year_column], "Training payload")

    all_missing_z = [column for column in z_variables if frame[column].isna().all()]
    if all_missing_z:
        raise ValueError(
            "The following adjustment variables are entirely missing in the "
            f"training data: {all_missing_z}"
        )

    frame = frame.reset_index(drop=True)
    diagnostics.update(
        {
            "rows_used": int(len(frame)),
            "postal_codes": int(frame[postal_column].nunique()),
            "year_min": int(frame[year_column].min()),
            "year_max": int(frame[year_column].max()),
            "treatment_min": float(frame[treatment].min()),
            "treatment_max": float(frame[treatment].max()),
        }
    )
    return frame, diagnostics


def stable_group_seed(group_value: object, base_seed: int) -> int:
    """Create a reproducible per-group seed independent of Python hash state."""
    payload = f"{base_seed}|{group_value}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little") % (2**32 - 1)


def shuffle_treatment_within_postal(
    frame: pd.DataFrame,
    *,
    treatment: str,
    postal_column: str,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Permute treatment values independently within every postal code."""
    placebo = frame.copy()
    shuffled = pd.Series(index=frame.index, dtype=float)

    groups_unchanged_by_design = 0
    groups_with_one_row = 0
    groups_with_constant_treatment = 0

    for postal_code, indices in frame.groupby(postal_column, sort=True).groups.items():
        index = pd.Index(indices)
        values = frame.loc[index, treatment].to_numpy(dtype=float, copy=True)

        if len(values) == 1:
            groups_with_one_row += 1
        if np.unique(values).size == 1:
            groups_with_constant_treatment += 1

        rng = np.random.default_rng(stable_group_seed(postal_code, seed))
        permuted = values[rng.permutation(len(values))]
        shuffled.loc[index] = permuted

        if np.array_equal(values, permuted):
            groups_unchanged_by_design += 1

        if not np.array_equal(np.sort(values), np.sort(permuted)):
            raise RuntimeError(
                f"Treatment distribution changed during shuffling for {postal_code}."
            )

    placebo[treatment] = shuffled.astype(float)

    diagnostics = {
        "shuffle_mode": "within_postal",
        "postal_groups": int(frame[postal_column].nunique()),
        "groups_with_one_row": int(groups_with_one_row),
        "groups_with_constant_treatment": int(groups_with_constant_treatment),
        "groups_with_identical_order_after_shuffle": int(groups_unchanged_by_design),
        "rows_with_same_treatment_after_shuffle": int(
            np.isclose(
                frame[treatment].to_numpy(dtype=float),
                placebo[treatment].to_numpy(dtype=float),
            ).sum()
        ),
        "treatment_distribution_preserved_globally": bool(
            np.allclose(
                np.sort(frame[treatment].to_numpy(dtype=float)),
                np.sort(placebo[treatment].to_numpy(dtype=float)),
            )
        ),
    }
    return placebo, diagnostics


def build_rf_pipeline(parameters: dict[str, Any]) -> Pipeline:
    """Construct the median-imputation plus Random Forest S-learner."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("rf", RandomForestRegressor(**parameters)),
        ]
    )


def regression_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
) -> dict[str, Any]:
    """Compute MAE, RMSE, and R-squared."""
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    return {
        "mae": float(mean_absolute_error(true, pred)),
        "rmse": float(np.sqrt(mean_squared_error(true, pred))),
        "r2": float(r2_score(true, pred)) if true.size > 1 else None,
        "n_rows": int(true.size),
    }


def group_oof_predictions(
    frame: pd.DataFrame,
    *,
    features: Sequence[str],
    outcome: str,
    group_column: str,
    requested_splits: int,
    rf_parameters: dict[str, Any],
) -> tuple[np.ndarray, pd.DataFrame, int]:
    """Generate postal-group-aware out-of-fold placebo predictions."""
    n_groups = int(frame[group_column].nunique())
    n_splits = min(int(requested_splits), n_groups)
    if n_splits < 2:
        raise ValueError("GroupKFold requires at least two postal-code groups.")
    if n_splits != requested_splits:
        LOGGER.warning(
            "Requested %d folds but only %d postal groups are available; using %d.",
            requested_splits,
            n_groups,
            n_splits,
        )

    splitter = GroupKFold(n_splits=n_splits)
    predictions = np.full(len(frame), np.nan, dtype=float)
    fold_rows: list[dict[str, Any]] = []

    X = frame.loc[:, list(features)]
    y = frame[outcome]
    groups = frame[group_column]

    for fold_number, (train_index, validation_index) in enumerate(
        splitter.split(X, y, groups),
        start=1,
    ):
        model = build_rf_pipeline(rf_parameters)
        model.fit(X.iloc[train_index], y.iloc[train_index])
        fold_prediction = model.predict(X.iloc[validation_index])
        predictions[validation_index] = fold_prediction

        fold_rows.append(
            {
                "fold": int(fold_number),
                "n_train_rows": int(len(train_index)),
                "n_validation_rows": int(len(validation_index)),
                "n_train_postal_codes": int(groups.iloc[train_index].nunique()),
                "n_validation_postal_codes": int(
                    groups.iloc[validation_index].nunique()
                ),
                **regression_metrics(y.iloc[validation_index], fold_prediction),
            }
        )

    if np.isnan(predictions).any():
        raise RuntimeError("Some rows did not receive an out-of-fold prediction.")

    return predictions, pd.DataFrame(fold_rows), n_splits


def load_reference_grid_and_postals(
    path: Path,
    *,
    postal_column: str,
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Read the exact grid and postal set from the observed curve export."""
    curves = read_table(path)
    required = [postal_column, "t", "yhat"]
    missing = [column for column in required if column not in curves.columns]
    if missing:
        raise ValueError(f"Observed curve file is missing required columns: {missing}")

    curves[postal_column] = standardize_postal_codes(curves[postal_column])
    curves["t"] = pd.to_numeric(curves["t"], errors="coerce")
    curves = curves.dropna(subset=[postal_column, "t"]).copy()

    duplicated = curves.duplicated([postal_column, "t"], keep=False)
    if duplicated.any():
        raise ValueError("Observed curve file contains duplicated PostalCode x t rows.")

    grid = np.sort(curves["t"].unique().astype(float))
    if grid.size < 2 or not np.all(np.diff(grid) > 0):
        raise ValueError("Observed curve treatment grid is invalid.")

    postal_codes = sorted(curves[postal_column].astype(str).unique().tolist())
    expected_per_postal = grid.size
    counts = curves.groupby(postal_column)["t"].nunique()
    invalid = counts[counts != expected_per_postal]
    if not invalid.empty:
        raise ValueError(
            "Observed curve file does not use the same treatment grid for every "
            f"postal code: {invalid.to_dict()}"
        )

    metadata = {
        "reference_curve_path": str(path),
        "grid_points": int(grid.size),
        "grid_min": float(grid[0]),
        "grid_max": float(grid[-1]),
        "postal_codes": int(len(postal_codes)),
    }
    return grid, postal_codes, metadata


def postal_support_bounds(
    values: pd.Series,
    percentiles: tuple[float, float],
) -> tuple[float, float]:
    """Calculate a descriptive within-postal treatment support interval."""
    numeric = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if numeric.size < 2 or np.unique(numeric).size < 2:
        return float("nan"), float("nan")

    lower, upper = np.percentile(numeric, percentiles)
    if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
        lower, upper = np.min(numeric), np.max(numeric)
    return float(lower), float(upper)


def representative_z_profile(
    postal_frame: pd.DataFrame,
    z_variables: Sequence[str],
) -> pd.Series:
    """Hold Z at the within-postal-code mean, matching the observed analysis."""
    return postal_frame.loc[:, list(z_variables)].mean(axis=0, skipna=True)


def build_placebo_curves(
    model: Pipeline,
    placebo_train: pd.DataFrame,
    *,
    z_variables: Sequence[str],
    treatment: str,
    postal_column: str,
    grid: np.ndarray,
    expected_postal_codes: Sequence[str],
    residual_lower: float,
    residual_upper: float,
    support_percentiles: tuple[float, float],
) -> pd.DataFrame:
    """Generate placebo curves on the observed analysis's exact global grid."""
    training_postals = sorted(
        placebo_train[postal_column].astype(str).unique().tolist()
    )
    expected = sorted(str(value) for value in expected_postal_codes)
    if training_postals != expected:
        missing_in_training = sorted(set(expected) - set(training_postals))
        missing_in_reference = sorted(set(training_postals) - set(expected))
        raise ValueError(
            "Postal-code sets differ between the training payload and observed "
            "curve export. "
            f"Missing in training: {missing_in_training}; "
            f"missing in observed curves: {missing_in_reference}."
        )

    features = [*z_variables, treatment]
    curve_frames: list[pd.DataFrame] = []

    for postal_code, postal_frame in placebo_train.groupby(postal_column, sort=True):
        profile = representative_z_profile(postal_frame, z_variables)
        counterfactual = pd.DataFrame(
            np.repeat(profile.to_numpy(dtype=float)[None, :], len(grid), axis=0),
            columns=list(z_variables),
        )
        counterfactual[treatment] = grid
        prediction = model.predict(counterfactual.loc[:, features])

        support_lower, support_upper = postal_support_bounds(
            postal_frame[treatment], support_percentiles
        )
        if np.isfinite(support_lower) and np.isfinite(support_upper):
            supported = (grid >= support_lower) & (grid <= support_upper)
        else:
            supported = np.zeros(len(grid), dtype=bool)

        curve_frames.append(
            pd.DataFrame(
                {
                    postal_column: str(postal_code),
                    "t": grid.astype(float),
                    "yhat": prediction.astype(float),
                    "lwr": (prediction + residual_lower).astype(float),
                    "upr": (prediction + residual_upper).astype(float),
                    "supported_flag": supported.astype(bool),
                    "postal_t_support_low": support_lower,
                    "postal_t_support_high": support_upper,
                    "n_postal_training_observations": int(len(postal_frame)),
                }
            )
        )

    return pd.concat(curve_frames, ignore_index=True)


def parse_max_features(value: str) -> str | float | int | None:
    """Parse a Random Forest max_features CLI value."""
    lowered = value.strip().casefold()
    if lowered in {"sqrt", "log2"}:
        return lowered
    if lowered in {"none", "null"}:
        return None
    try:
        numeric = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "max-features must be sqrt, log2, none, an integer, or a float."
        ) from exc
    if numeric.is_integer() and numeric >= 1:
        return int(numeric)
    if 0 < numeric <= 1:
        return float(numeric)
    raise argparse.ArgumentTypeError(
        "Numeric max-features must be an integer >=1 or a float in (0, 1]."
    )


def resolve_paths(
    args: argparse.Namespace,
    season: str,
) -> tuple[Path, Path, Path, Path]:
    """Resolve season-aware defaults unless explicit paths are provided."""
    z_path = (
        Path(args.z_path)
        if args.z_path
        else Path(args.z_root) / season / f"{season}_final_Z.csv"
    )
    train_path = (
        Path(args.train_path)
        if args.train_path
        else Path(args.positivity_root)
        / season
        / f"{season}_trimmed_slearner_payload.csv"
    )
    real_curves_path = (
        Path(args.real_curves_path)
        if args.real_curves_path
        else Path(args.real_curves_root)
        / season
        / f"{season}_rf_postal_dose_response_curves.csv"
    )
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path(args.output_root) / season
    )
    return z_path, train_path, real_curves_path, output_dir


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """Run the season-specific Random Forest placebo refutation."""
    season = args.season.upper()
    if season not in VALID_SEASONS:
        raise ValueError(f"season must be one of {VALID_SEASONS}; received {season!r}.")

    treatment = f"{season} Water Def Excess"
    z_path, train_path, real_curves_path, output_dir = resolve_paths(args, season)
    output_dir.mkdir(parents=True, exist_ok=True)

    z_variables, z_sources = load_adjustment_variables(
        z_path,
        treatment=treatment,
        outcome=args.outcome,
        postal_column=args.postal_column,
        year_column=args.year_column,
    )
    LOGGER.info("Loaded %d adjustment variables from %s", len(z_variables), z_path)

    training_raw = read_table(train_path)
    training, training_diagnostics = prepare_training_data(
        training_raw,
        z_variables=z_variables,
        treatment=treatment,
        outcome=args.outcome,
        postal_column=args.postal_column,
        year_column=args.year_column,
        start_year=args.train_start_year,
        end_year=args.train_end_year,
    )

    grid, reference_postals, reference_metadata = load_reference_grid_and_postals(
        real_curves_path,
        postal_column=args.postal_column,
    )

    placebo_train, shuffle_diagnostics = shuffle_treatment_within_postal(
        training,
        treatment=treatment,
        postal_column=args.postal_column,
        seed=args.seed,
    )

    features = [*z_variables, treatment]
    rf_parameters = dict(RF_DEFAULTS)
    rf_parameters.update(
        {
            "n_estimators": args.n_estimators,
            "max_depth": args.max_depth,
            "min_samples_leaf": args.min_samples_leaf,
            "min_samples_split": args.min_samples_split,
            "max_features": args.max_features,
            "n_jobs": args.n_jobs,
            "random_state": args.seed,
        }
    )

    oof_prediction, fold_metrics, used_folds = group_oof_predictions(
        placebo_train,
        features=features,
        outcome=args.outcome,
        group_column=args.postal_column,
        requested_splits=args.group_folds,
        rf_parameters=rf_parameters,
    )
    oof_metrics = regression_metrics(placebo_train[args.outcome], oof_prediction)
    residuals = (
        placebo_train[args.outcome].to_numpy(dtype=float) - oof_prediction
    )
    residual_lower, residual_upper = np.percentile(
        residuals,
        [args.band_lower, args.band_upper],
    )

    final_model = build_rf_pipeline(rf_parameters)
    final_model.fit(placebo_train.loc[:, features], placebo_train[args.outcome])

    curves = build_placebo_curves(
        final_model,
        placebo_train,
        z_variables=z_variables,
        treatment=treatment,
        postal_column=args.postal_column,
        grid=grid,
        expected_postal_codes=reference_postals,
        residual_lower=float(residual_lower),
        residual_upper=float(residual_upper),
        support_percentiles=(args.support_lower, args.support_upper),
    )

    curves_path = output_dir / f"{season}_rf_placebo_postal_dose_response_curves.csv"
    summary_path = output_dir / f"{season}_rf_placebo_summary.json"
    curves.to_csv(curves_path, index=False)

    summary: dict[str, Any] = {
        "season": season,
        "treatment": treatment,
        "outcome": args.outcome,
        "shuffle_mode": "within_postal",
        "seed": int(args.seed),
        "inputs": {
            "z_path": str(z_path),
            "training_payload_path": str(train_path),
            "observed_curves_path": str(real_curves_path),
        },
        "outputs": {
            "placebo_curves_path": str(curves_path),
        },
        "training_diagnostics": training_diagnostics,
        "shuffle_diagnostics": shuffle_diagnostics,
        "adjustment_variables": z_variables,
        "adjustment_sources": z_sources,
        "features": features,
        "groupkfold": {
            "requested_folds": int(args.group_folds),
            "used_folds": int(used_folds),
            "fold_metrics": fold_metrics.to_dict("records"),
            "oof_metrics": oof_metrics,
        },
        "residual_bands": {
            "quantiles": [float(args.band_lower), float(args.band_upper)],
            "lower_residual": float(residual_lower),
            "upper_residual": float(residual_upper),
        },
        "reference_curves": reference_metadata,
        "support_percentiles": [
            float(args.support_lower),
            float(args.support_upper),
        ],
        "random_forest_parameters": rf_parameters,
        "n_curve_rows": int(len(curves)),
        "n_curve_postal_codes": int(curves[args.postal_column].nunique()),
        "script_version": "1.0",
    }

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    LOGGER.info("Saved placebo curves to %s", curves_path)
    LOGGER.info("Saved placebo summary to %s", summary_path)
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Build command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate Random Forest within-postal placebo dose-response curves."
    )
    parser.add_argument("--season", required=True, choices=VALID_SEASONS)
    parser.add_argument("--z-root", default=str(Z_ROOT_DEFAULT))
    parser.add_argument("--positivity-root", default=str(POSITIVITY_ROOT_DEFAULT))
    parser.add_argument("--real-curves-root", default=str(REAL_CURVES_ROOT_DEFAULT))
    parser.add_argument("--output-root", default=str(OUTPUT_ROOT_DEFAULT))
    parser.add_argument("--z-path", default=None)
    parser.add_argument("--train-path", default=None)
    parser.add_argument("--real-curves-path", default=None)
    parser.add_argument("--output-dir", default=None)

    parser.add_argument("--postal-column", default=POSTAL_DEFAULT)
    parser.add_argument("--year-column", default=YEAR_DEFAULT)
    parser.add_argument("--outcome", default=OUTCOME_DEFAULT)
    parser.add_argument("--train-start-year", type=int, default=1982)
    parser.add_argument("--train-end-year", type=int, default=2016)

    parser.add_argument("--group-folds", type=int, default=7)
    parser.add_argument("--band-lower", type=float, default=2.5)
    parser.add_argument("--band-upper", type=float, default=97.5)
    parser.add_argument("--support-lower", type=float, default=1.0)
    parser.add_argument("--support-upper", type=float, default=99.0)

    parser.add_argument("--n-estimators", type=int, default=800)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--min-samples-leaf", type=int, default=2)
    parser.add_argument("--min-samples-split", type=int, default=4)
    parser.add_argument(
        "--max-features",
        type=parse_max_features,
        default="sqrt",
    )
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    """Validate numerical command-line arguments."""
    if args.train_start_year > args.train_end_year:
        raise ValueError("train-start-year must not exceed train-end-year.")
    if args.group_folds < 2:
        raise ValueError("group-folds must be at least 2.")
    if not 0 <= args.band_lower < args.band_upper <= 100:
        raise ValueError("Residual-band quantiles must satisfy 0 <= lower < upper <= 100.")
    if not 0 <= args.support_lower < args.support_upper <= 100:
        raise ValueError("Support percentiles must satisfy 0 <= lower < upper <= 100.")
    if args.n_estimators < 1:
        raise ValueError("n-estimators must be at least 1.")


def main() -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)s | %(message)s",
    )
    try:
        validate_args(args)
        run_pipeline(args)
    except Exception as exc:
        LOGGER.error("%s", exc)
        if args.log_level == "DEBUG":
            raise
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
