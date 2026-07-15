#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
construct_study_dataset.py

Publication-ready data construction pipeline for the PEI potato yield study.

This script combines the original data-construction steps into one reproducible
workflow:

    1. Estimate planting date for each PostalCode x Year from daily climate data.
    2. Construct seasonal agroclimatic features from daily climate records.
    3. Encode yield persistence with leakage-safe lagged yield variables.
    4. Merge engineered yield, seasonal climate, and postal-level soil properties.

Expected project layout
-----------------------
Place input files under a generic data directory.

    data_path/
        daily_climate/
            post_rep_stats_daily_*.csv
        potato_yield_agg.csv
        all_soil_Area_Weighted.csv

Default command
---------------
    python construct_study_dataset.py

Command with explicit paths
---------------------------
    python construct_study_dataset.py \
        --daily-climate-dir data_path/daily_climate \
        --daily-climate-pattern "post_rep_stats_daily_*.csv" \
        --yield-file data_path/potato_yield_agg.csv \
        --soil-file data_path/all_soil_Area_Weighted.csv \
        --output-dir data_path/constructed_dataset

Required input columns
----------------------
Daily climate CSV files, one or more files matching --daily-climate-pattern:
    - PostZIP
    - Date
    - Year
    - Min Temp (°C)
    - Max Temp (°C)
    - Mean Temp (°C)
    - Wind Spd (m/s)
    - Global Radiation (MJ/m²)
    - Precip. Amount (mm)
    - Rel Hum (%)

Yield CSV:
    - PostalCode
    - Year
    - Act_Yield

    Act_Yield is assumed to be in hundredweight per acre (cwt/ac) and is
    converted to tonnes per acre (t/ac) using 1 cwt/ac = 0.050802 t/ac.

Soil CSV:
    - PostalCode
    - Any additional postal-level soil-property columns to be merged into the
      final PostalCode x Year dataset.

Generated outputs
-----------------
The script writes the following files to --output-dir:
    - planting_date.csv
    - augmented_seasonal_climate.csv
    - engineered_crop.csv
    - merged_yield_climate_soil.csv

Notes on agronomic feature construction
---------------------------------------
Planting date rule:
    The first date within the PEI planting window is selected when the daily
    temperature sequence satisfies all conditions:
        1. mean temperature >= BASE_TEMP for K_CONSEC consecutive days;
        2. no Tmin below FROST_LIMIT during the next FROST_HORIZON days;
        3. cumulative GDD7 from Jan 1 is at least X_GDD.

Season windows:
    GS: planting date to September 30
    SS: planting date to June 30
    MS: July 1 to August 15
    LS: August 16 to September 30

Water deficit/excess:
    stage water deficit/excess = accumulated precipitation - accumulated ETc.
    Negative values indicate water deficit relative to crop evapotranspiration.

GDD7 convention:
    Daily GDD7 = max(0, mean temperature - 7°C).
    In the seasonal table, SS Acc GDD7 is cumulative from planting to June 30,
    MS Acc GDD7 is cumulative from planting to August 15, and LS/GS Acc GDD7 is
    cumulative from planting to September 30. This preserves the original study
    framework convention.

FAO-56 ET0 note:
    Daily ET0 is computed using the FAO-56 Penman-Monteith equation. Net
    radiation is approximated as (1 - albedo) * incoming global radiation,
    following the original pipeline implementation.
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


# =============================================================================
# Configuration constants
# =============================================================================

# Daily climate input columns
POSTAL_COL = "PostZIP"
DATE_COL = "Date"
YEAR_COL = "Year"
TMIN_COL = "Min Temp (°C)"
TMAX_COL = "Max Temp (°C)"
TMEAN_COL = "Mean Temp (°C)"
WIND_COL = "Wind Spd (m/s)"
RAD_COL = "Global Radiation (MJ/m²)"
RAIN_COL = "Precip. Amount (mm)"
RH_COL = "Rel Hum (%)"

DAILY_CLIMATE_REQUIRED_COLS = [
    POSTAL_COL,
    DATE_COL,
    YEAR_COL,
    TMIN_COL,
    TMAX_COL,
    TMEAN_COL,
    WIND_COL,
    RAD_COL,
    RAIN_COL,
    RH_COL,
]

# Yield input columns
YIELD_POSTAL_COL = "PostalCode"
YIELD_YEAR_COL = "Year"
ACTUAL_YIELD_COL = "Act_Yield"
YIELD_REQUIRED_COLS = [YIELD_POSTAL_COL, YIELD_YEAR_COL, ACTUAL_YIELD_COL]

# Soil input columns
SOIL_POSTAL_COL = "PostalCode"
SOIL_REQUIRED_COLS = [SOIL_POSTAL_COL]

# Planting-date output columns
PLANT_POSTAL_COL = "PostalZip"
PLANT_YEAR_COL = "Year"
PLANT_DATE_COL = "Planting_Date"

# Planting rule parameters
BASE_TEMP = 7.0          # °C, base temperature for GDD7 and warm-day screening
K_CONSEC = 2             # required number of consecutive warm days
FROST_HORIZON = 7        # look-ahead period in days
FROST_LIMIT = -2.0       # °C; no Tmin below this threshold in look-ahead period
PEI_START = (5, 1)       # May 1
PEI_END = (5, 31)        # May 31
X_GDD = 20.0             # cumulative GDD7 threshold from Jan 1

# FAO-56 / ET parameters
ALTITUDE_M = 0.0         # PEI is near sea level; update if station elevation is known
ALBEDO = 0.23
YIELD_CWT_AC_TO_T_AC = 0.050802


# =============================================================================
# General utilities
# =============================================================================


def read_csv_robust(path: str | Path, encodings: Sequence[str] | None = None) -> pd.DataFrame:
    """Read a CSV using several common encodings to avoid encoding failures."""
    if encodings is None:
        encodings = ("utf-8", "utf-8-sig", "cp1252", "latin-1")

    last_error: Exception | None = None
    for encoding in encodings:
        try:
            return pd.read_csv(path, encoding=encoding)
        except Exception as exc:  # pragma: no cover - keeps robust fallback simple
            last_error = exc

    # Final fallback for older pandas versions without encoding_errors support.
    try:
        return pd.read_csv(path, encoding="utf-8", encoding_errors="replace")
    except TypeError:
        from io import StringIO

        with open(path, "rb") as file:
            raw = file.read().decode("utf-8", errors="replace")
        return pd.read_csv(StringIO(raw))
    except Exception as exc:
        raise last_error or exc


def check_required_columns(df: pd.DataFrame, required_cols: Iterable[str], table_name: str) -> None:
    """Raise a clear error if a table is missing required columns."""
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"{table_name} is missing required column(s): {missing}")


def standardize_postal_code(series: pd.Series) -> pd.Series:
    """Convert postal codes to uppercase, remove leading/trailing and internal spaces."""
    return (
        series.astype(str)
        .str.strip()
        .str.upper()
        .str.replace(r"\s+", "", regex=True)
    )


def make_output_dir(output_dir: str | Path) -> Path:
    """Create output directory if needed and return it as a Path object."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


# =============================================================================
# Step 1: Planting-date estimation
# =============================================================================


def compute_gdd7(tmax: pd.Series, tmin: pd.Series, base_temp: float = BASE_TEMP) -> pd.Series:
    """Compute daily GDD7 as max(0, ((Tmax + Tmin) / 2) - base_temp)."""
    tmean = (tmax + tmin) / 2.0
    return (tmean - base_temp).clip(lower=0.0)


def is_within_month_day_window(
    date_value: pd.Timestamp,
    start_md: tuple[int, int] = PEI_START,
    end_md: tuple[int, int] = PEI_END,
) -> bool:
    """Return whether a date falls within an inclusive month-day window."""
    if pd.isna(date_value):
        return False

    month, day = int(date_value.month), int(date_value.day)
    starts_after = (month > start_md[0]) or (month == start_md[0] and day >= start_md[1])
    ends_before = (month < end_md[0]) or (month == end_md[0] and day <= end_md[1])
    return starts_after and ends_before


def estimate_first_planting_date_for_year(group: pd.DataFrame) -> pd.Timestamp:
    """Estimate the first eligible planting date for one PostalCode x Year group."""
    group = group.sort_values(DATE_COL).copy()

    tmin = pd.to_numeric(group[TMIN_COL], errors="coerce")
    tmax = pd.to_numeric(group[TMAX_COL], errors="coerce")
    tmean_proxy = (tmax + tmin) / 2.0

    # Cumulative GDD7 from Jan 1.
    group["gdd7_cum_jan1"] = compute_gdd7(tmax, tmin).cumsum()

    # Warm streak: mean temperature >= BASE_TEMP for K_CONSEC consecutive days.
    warm = (tmean_proxy >= BASE_TEMP).astype(int)
    warm_group_id = (warm != warm.shift()).cumsum()
    warm_run_length = warm.groupby(warm_group_id).cumsum()
    group["warm_streak_geK"] = warm_run_length >= K_CONSEC

    # Frost safety: require no Tmin below FROST_LIMIT over the next FROST_HORIZON days.
    lookahead_cols = [tmin.shift(-i) for i in range(1, FROST_HORIZON + 1)]
    lookahead_min = pd.concat(lookahead_cols, axis=1).min(axis=1, skipna=False)
    group["no_frost_nextH"] = lookahead_min >= FROST_LIMIT

    dates = pd.to_datetime(group[DATE_COL], errors="coerce")
    group["in_pei_window"] = dates.apply(is_within_month_day_window)
    group["gdd_gate"] = group["gdd7_cum_jan1"] >= X_GDD

    eligible = group[
        group["warm_streak_geK"]
        & group["no_frost_nextH"]
        & group["in_pei_window"]
        & group["gdd_gate"]
    ]

    if eligible.empty:
        return pd.NaT
    return pd.to_datetime(eligible[DATE_COL], errors="coerce").min()


def load_daily_climate(daily_climate_dir: str | Path, file_pattern: str) -> pd.DataFrame:
    """Load and combine all daily climate CSV files."""
    search_pattern = os.path.join(str(daily_climate_dir), file_pattern)
    climate_files = sorted(glob.glob(search_pattern))

    if not climate_files:
        raise FileNotFoundError(f"No daily climate files matched: {search_pattern}")

    frames: list[pd.DataFrame] = []
    for file_path in climate_files:
        frame = read_csv_robust(file_path)
        frame.columns = [str(col).strip() for col in frame.columns]
        check_required_columns(frame, DAILY_CLIMATE_REQUIRED_COLS, table_name=Path(file_path).name)
        frame["source_file"] = Path(file_path).name
        frames.append(frame)

    daily = pd.concat(frames, ignore_index=True)
    daily[DATE_COL] = pd.to_datetime(daily[DATE_COL], errors="coerce")
    daily[YEAR_COL] = pd.to_numeric(daily[YEAR_COL], errors="coerce").astype("Int64")
    daily[POSTAL_COL] = standardize_postal_code(daily[POSTAL_COL])

    # Ensure numeric climate variables are numeric before calculations.
    numeric_cols = [TMIN_COL, TMAX_COL, TMEAN_COL, WIND_COL, RAD_COL, RAIN_COL, RH_COL]
    for col in numeric_cols:
        daily[col] = pd.to_numeric(daily[col], errors="coerce")

    daily = daily.dropna(subset=[POSTAL_COL, DATE_COL, YEAR_COL]).copy()
    daily[YEAR_COL] = daily[YEAR_COL].astype(int)

    return daily


def estimate_planting_dates(daily_climate: pd.DataFrame) -> pd.DataFrame:
    """Estimate planting date for every PostalCode x Year group."""
    check_required_columns(daily_climate, DAILY_CLIMATE_REQUIRED_COLS, "daily_climate")

    rows: list[dict[str, object]] = []
    grouped = daily_climate.groupby([POSTAL_COL, YEAR_COL], sort=True)
    for (postal_code, year), group in grouped:
        planting_date = estimate_first_planting_date_for_year(group)
        rows.append(
            {
                PLANT_POSTAL_COL: postal_code,
                PLANT_YEAR_COL: int(year),
                PLANT_DATE_COL: planting_date,
            }
        )

    planting = pd.DataFrame(rows).sort_values([PLANT_POSTAL_COL, PLANT_YEAR_COL]).reset_index(drop=True)
    return planting


# =============================================================================
# Step 2: Seasonal climate feature construction
# =============================================================================


def saturation_vapour_pressure(temperature_c: pd.Series | np.ndarray | float) -> pd.Series | np.ndarray | float:
    """Saturation vapour pressure es(T) in kPa for temperature T in °C."""
    return 0.6108 * np.exp(17.27 * temperature_c / (temperature_c + 237.3))


def fao56_penman_monteith_et0(
    rs: pd.Series | np.ndarray,
    t_mean: pd.Series | np.ndarray,
    t_max: pd.Series | np.ndarray,
    t_min: pd.Series | np.ndarray,
    rh_mean: pd.Series | np.ndarray,
    u2: pd.Series | np.ndarray,
    altitude_m: float = ALTITUDE_M,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute daily reference evapotranspiration ET0 using FAO-56 Penman-Monteith.

    Returns
    -------
    et0 : np.ndarray
        Daily reference evapotranspiration in mm/day.
    es : np.ndarray
        Saturation vapour pressure in kPa.
    ea : np.ndarray
        Actual vapour pressure in kPa.
    """
    rs = np.asarray(rs, dtype=float)
    t_mean = np.asarray(t_mean, dtype=float)
    t_max = np.asarray(t_max, dtype=float)
    t_min = np.asarray(t_min, dtype=float)
    rh_mean = np.asarray(rh_mean, dtype=float)
    u2 = np.asarray(u2, dtype=float)

    es_tmax = saturation_vapour_pressure(t_max)
    es_tmin = saturation_vapour_pressure(t_min)
    es = (es_tmax + es_tmin) / 2.0
    ea = es * (rh_mean / 100.0)

    es_tmean = saturation_vapour_pressure(t_mean)
    delta = 4098.0 * es_tmean / (t_mean + 237.3) ** 2

    pressure = 101.3 * ((293.0 - 0.0065 * altitude_m) / 293.0) ** 5.26
    gamma = 0.000665 * pressure
    net_radiation = (1.0 - ALBEDO) * rs
    soil_heat_flux = 0.0

    et0 = (
        0.408 * delta * (net_radiation - soil_heat_flux)
        + gamma * (900.0 / (t_mean + 273.0)) * u2 * (es - ea)
    ) / (delta + gamma * (1.0 + 0.34 * u2))

    return et0, es, ea


def assign_crop_coefficient(gdd_cum_since_planting: pd.Series | np.ndarray) -> np.ndarray:
    """Assign Kc using a GDD7-based crop coefficient curve."""
    gdd = np.asarray(gdd_cum_since_planting, dtype=float)
    return np.select(
        [
            gdd < 300,
            (gdd >= 300) & (gdd < 600),
            (gdd >= 600) & (gdd < 900),
            gdd >= 900,
        ],
        [0.70, 0.90, 1.15, 0.85],
        default=np.nan,
    )


def add_season_indicators(daily: pd.DataFrame, planting_dates: pd.DataFrame) -> pd.DataFrame:
    """Merge planting dates into daily records and create seasonal masks."""
    planting = planting_dates.rename(
        columns={PLANT_POSTAL_COL: POSTAL_COL, PLANT_YEAR_COL: YEAR_COL}
    ).copy()
    planting[POSTAL_COL] = standardize_postal_code(planting[POSTAL_COL])
    planting[PLANT_DATE_COL] = pd.to_datetime(planting[PLANT_DATE_COL], errors="coerce")

    climate = daily.merge(
        planting[[POSTAL_COL, YEAR_COL, PLANT_DATE_COL]],
        on=[POSTAL_COL, YEAR_COL],
        how="left",
        validate="many_to_one",
    )

    # Keep only postal-year records where planting date was successfully estimated.
    climate = climate.dropna(subset=[PLANT_DATE_COL]).copy()

    year_as_string = climate[YEAR_COL].astype(str)
    climate["gs_start"] = climate[PLANT_DATE_COL]
    climate["gs_end"] = pd.to_datetime(year_as_string + "-09-30")
    climate["ss_end"] = pd.to_datetime(year_as_string + "-06-30")
    climate["ms_start"] = pd.to_datetime(year_as_string + "-07-01")
    climate["ms_end"] = pd.to_datetime(year_as_string + "-08-15")
    climate["ls_start"] = pd.to_datetime(year_as_string + "-08-16")
    climate["ls_end"] = climate["gs_end"]

    climate["in_gs"] = (climate[DATE_COL] >= climate["gs_start"]) & (climate[DATE_COL] <= climate["gs_end"])
    climate["in_ss"] = (climate[DATE_COL] >= climate["gs_start"]) & (climate[DATE_COL] <= climate["ss_end"])
    climate["in_ms"] = (climate[DATE_COL] >= climate["ms_start"]) & (climate[DATE_COL] <= climate["ms_end"])
    climate["in_ls"] = (climate[DATE_COL] >= climate["ls_start"]) & (climate[DATE_COL] <= climate["ls_end"])
    climate["before_plant"] = climate[DATE_COL] < climate[PLANT_DATE_COL]

    return climate


def add_daily_agroclimatic_features(climate: pd.DataFrame) -> pd.DataFrame:
    """Compute daily GDD7, cumulative GDD7, VPD, ET0, Kc, and ETc."""
    climate = climate.sort_values([POSTAL_COL, YEAR_COL, DATE_COL]).copy()

    climate["GDD7_day"] = (climate[TMEAN_COL] - BASE_TEMP).clip(lower=0.0)
    climate.loc[~climate["in_gs"], "GDD7_day"] = 0.0
    climate["GDD7_cum"] = climate.groupby([POSTAL_COL, YEAR_COL], sort=False)["GDD7_day"].cumsum()

    et0, es, ea = fao56_penman_monteith_et0(
        rs=climate[RAD_COL].to_numpy(),
        t_mean=climate[TMEAN_COL].to_numpy(),
        t_max=climate[TMAX_COL].to_numpy(),
        t_min=climate[TMIN_COL].to_numpy(),
        rh_mean=climate[RH_COL].to_numpy(),
        u2=climate[WIND_COL].to_numpy(),
        altitude_m=ALTITUDE_M,
    )

    climate["ET0"] = et0
    climate["es_kPa"] = es
    climate["ea_kPa"] = ea
    climate["VPD_kPa"] = climate["es_kPa"] - climate["ea_kPa"]

    climate["Kc"] = assign_crop_coefficient(climate["GDD7_cum"])
    climate["ETc"] = climate["ET0"] * climate["Kc"]
    climate.loc[~climate["in_gs"], "ETc"] = 0.0

    return climate


def aggregate_one_postal_year(group: pd.DataFrame) -> pd.Series:
    """Aggregate daily climate records to one PostalCode x Year row."""
    gs = group["in_gs"]
    ss = group["in_ss"]
    ms = group["in_ms"]
    ls = group["in_ls"]
    before_plant = group["before_plant"]

    output: dict[str, float] = {}

    def add_stage(stage: str, mask: pd.Series) -> None:
        output[f"{stage}_Mean_Min_Temp"] = group.loc[mask, TMIN_COL].mean()
        output[f"{stage}_Mean_Max_Temp"] = group.loc[mask, TMAX_COL].mean()
        output[f"{stage}_Mean_Temp"] = group.loc[mask, TMEAN_COL].mean()
        output[f"{stage}_Mean_Wind_Spd"] = group.loc[mask, WIND_COL].mean()
        output[f"{stage}_Acc_Radiation"] = group.loc[mask, RAD_COL].sum()
        output[f"{stage}_Acc_Rain"] = group.loc[mask, RAIN_COL].sum()
        output[f"{stage}_Mean_VPD"] = group.loc[mask, "VPD_kPa"].mean()
        output[f"{stage}_Acc_ETc"] = group.loc[mask, "ETc"].sum()
        output[f"{stage}_Water_Def_Excess"] = output[f"{stage}_Acc_Rain"] - output[f"{stage}_Acc_ETc"]

    # Growing season: planting date to September 30.
    add_stage("GS", gs)
    output["Acc_Rain_bf_plant"] = group.loc[before_plant, RAIN_COL].sum()
    output["GS_Acc_GDD7"] = group.loc[gs, "GDD7_day"].sum()

    # Early season: planting date to June 30.
    add_stage("SS", ss)
    output["SS_Acc_GDD7"] = group.loc[ss, "GDD7_day"].sum()

    # Mid-season weather features are July 1 to August 15.
    # MS Acc GDD7 follows the original pipeline: cumulative from planting to August 15.
    add_stage("MS", ms)
    output["MS_Acc_GDD7"] = group.loc[
        (group[DATE_COL] >= group[PLANT_DATE_COL]) & (group[DATE_COL] <= group["ms_end"]),
        "GDD7_day",
    ].sum()

    # Late-season weather features are August 16 to September 30.
    # LS Acc GDD7 follows the original pipeline: cumulative from planting to September 30.
    add_stage("LS", ls)
    output["LS_Acc_GDD7"] = group.loc[
        (group[DATE_COL] >= group[PLANT_DATE_COL]) & (group[DATE_COL] <= group["ls_end"]),
        "GDD7_day",
    ].sum()

    # Reorder GDD7 columns to follow the original output sequence.
    ordered = {
        "GS_Mean_Min_Temp": output["GS_Mean_Min_Temp"],
        "GS_Mean_Max_Temp": output["GS_Mean_Max_Temp"],
        "GS_Mean_Temp": output["GS_Mean_Temp"],
        "GS_Mean_Wind_Spd": output["GS_Mean_Wind_Spd"],
        "GS_Acc_Radiation": output["GS_Acc_Radiation"],
        "Acc_Rain_bf_plant": output["Acc_Rain_bf_plant"],
        "GS_Acc_Rain": output["GS_Acc_Rain"],
        "GS_Acc_GDD7": output["GS_Acc_GDD7"],
        "GS_Mean_VPD": output["GS_Mean_VPD"],
        "GS_Acc_ETc": output["GS_Acc_ETc"],
        "GS_Water_Def_Excess": output["GS_Water_Def_Excess"],
        "SS_Mean_Min_Temp": output["SS_Mean_Min_Temp"],
        "SS_Mean_Max_Temp": output["SS_Mean_Max_Temp"],
        "SS_Mean_Temp": output["SS_Mean_Temp"],
        "SS_Mean_Wind_Spd": output["SS_Mean_Wind_Spd"],
        "SS_Acc_Radiation": output["SS_Acc_Radiation"],
        "SS_Acc_Rain": output["SS_Acc_Rain"],
        "SS_Acc_GDD7": output["SS_Acc_GDD7"],
        "SS_Mean_VPD": output["SS_Mean_VPD"],
        "SS_Acc_ETc": output["SS_Acc_ETc"],
        "SS_Water_Def_Excess": output["SS_Water_Def_Excess"],
        "MS_Mean_Min_Temp": output["MS_Mean_Min_Temp"],
        "MS_Mean_Max_Temp": output["MS_Mean_Max_Temp"],
        "MS_Mean_Temp": output["MS_Mean_Temp"],
        "MS_Mean_Wind_Spd": output["MS_Mean_Wind_Spd"],
        "MS_Acc_Radiation": output["MS_Acc_Radiation"],
        "MS_Acc_Rain": output["MS_Acc_Rain"],
        "MS_Acc_GDD7": output["MS_Acc_GDD7"],
        "MS_Mean_VPD": output["MS_Mean_VPD"],
        "MS_Acc_ETc": output["MS_Acc_ETc"],
        "MS_Water_Def_Excess": output["MS_Water_Def_Excess"],
        "LS_Mean_Min_Temp": output["LS_Mean_Min_Temp"],
        "LS_Mean_Max_Temp": output["LS_Mean_Max_Temp"],
        "LS_Mean_Temp": output["LS_Mean_Temp"],
        "LS_Mean_Wind_Spd": output["LS_Mean_Wind_Spd"],
        "LS_Acc_Radiation": output["LS_Acc_Radiation"],
        "LS_Acc_Rain": output["LS_Acc_Rain"],
        "LS_Acc_GDD7": output["LS_Acc_GDD7"],
        "LS_Mean_VPD": output["LS_Mean_VPD"],
        "LS_Acc_ETc": output["LS_Acc_ETc"],
        "LS_Water_Def_Excess": output["LS_Water_Def_Excess"],
    }

    return pd.Series(ordered)


def construct_seasonal_climate_features(
    daily_climate: pd.DataFrame,
    planting_dates: pd.DataFrame,
) -> pd.DataFrame:
    """Construct seasonal climate features at PostalCode x Year resolution."""
    climate = add_season_indicators(daily_climate, planting_dates)
    climate = add_daily_agroclimatic_features(climate)

    aggregation_columns = [
        DATE_COL,
        TMIN_COL,
        TMAX_COL,
        TMEAN_COL,
        WIND_COL,
        RAD_COL,
        RAIN_COL,
        PLANT_DATE_COL,
        "ms_end",
        "ls_end",
        "in_gs",
        "in_ss",
        "in_ms",
        "in_ls",
        "before_plant",
        "GDD7_day",
        "VPD_kPa",
        "ETc",
    ]

    seasonal = (
        climate.sort_values([POSTAL_COL, YEAR_COL, DATE_COL])
        .groupby([POSTAL_COL, YEAR_COL], sort=True)[aggregation_columns]
        .apply(aggregate_one_postal_year)
        .reset_index()
    )

    return seasonal


# =============================================================================
# Step 3: Yield persistence encoding
# =============================================================================


def engineer_yield_persistence_features(
    yield_file: str | Path,
    moving_average_window: int = 3,
) -> pd.DataFrame:
    """
    Construct leakage-safe yield persistence features.

    The output includes:
        - Yield_t/ac: converted observed yield in tonnes per acre.
        - Last_yield: previous observed yield for the same postal code.
        - Moving_Avg: lagged rolling mean over previous years.

    First-year values within a postal code are imputed using the same-year
    cross-sectional mean across postal codes, avoiding future information from
    the same postal code.
    """
    crop = read_csv_robust(yield_file)
    crop.columns = [str(col).strip() for col in crop.columns]
    check_required_columns(crop, YIELD_REQUIRED_COLS, "yield file")

    crop[YIELD_POSTAL_COL] = standardize_postal_code(crop[YIELD_POSTAL_COL])
    crop[YIELD_YEAR_COL] = pd.to_numeric(crop[YIELD_YEAR_COL], errors="coerce").astype("Int64")
    crop[ACTUAL_YIELD_COL] = pd.to_numeric(crop[ACTUAL_YIELD_COL], errors="coerce")
    crop = crop.dropna(subset=[YIELD_POSTAL_COL, YIELD_YEAR_COL, ACTUAL_YIELD_COL]).copy()
    crop[YIELD_YEAR_COL] = crop[YIELD_YEAR_COL].astype(int)

    crop["Yield_t/ac"] = crop[ACTUAL_YIELD_COL] * YIELD_CWT_AC_TO_T_AC
    crop = crop.sort_values([YIELD_POSTAL_COL, YIELD_YEAR_COL]).reset_index(drop=True)

    crop["Last_yield"] = crop.groupby(YIELD_POSTAL_COL, group_keys=False)["Yield_t/ac"].shift(1)
    crop["Moving_Avg"] = (
        crop.groupby(YIELD_POSTAL_COL, group_keys=False)["Yield_t/ac"]
        .apply(lambda series: series.shift(1).rolling(window=moving_average_window, min_periods=1).mean())
        .reset_index(level=0, drop=True)
    )

    first_year_mask = crop.groupby(YIELD_POSTAL_COL)[YIELD_YEAR_COL].rank(method="first") == 1
    same_year_mean = crop.groupby(YIELD_YEAR_COL)["Yield_t/ac"].transform("mean")
    crop.loc[first_year_mask, "Last_yield"] = same_year_mean[first_year_mask]
    crop.loc[first_year_mask, "Moving_Avg"] = same_year_mean[first_year_mask]

    # Enforce one row per PostalCode x Year after sorting. If duplicates exist,
    # the first sorted record is retained to reproduce the original pipeline.
    crop = crop.drop_duplicates(subset=[YIELD_POSTAL_COL, YIELD_YEAR_COL], keep="first")

    return crop[[YIELD_POSTAL_COL, YIELD_YEAR_COL, "Yield_t/ac", "Last_yield", "Moving_Avg"]]


# =============================================================================
# Step 4: Merge yield, climate, and soil data
# =============================================================================


def make_publication_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Rename engineered columns to the final publication-facing style."""
    rename_map = {
        "Yield_t/ac": "Yield t/ac",
        "Last_yield": "Lag Yield",
        "Moving_Avg": "Moving Avg",
        "GS_Mean_Min_Temp": "GS Mean Min Temp",
        "GS_Mean_Max_Temp": "GS Mean Max Temp",
        "GS_Mean_Temp": "GS Mean Temp",
        "GS_Mean_Wind_Spd": "GS Mean Wind Spd",
        "GS_Acc_Radiation": "GS Acc Radiation",
        "Acc_Rain_bf_plant": "Acc Rain bf Plant",
        "GS_Acc_Rain": "GS Acc Rain",
        "GS_Acc_GDD7": "GS Acc GDD7",
        "GS_Mean_VPD": "GS Mean VPD",
        "GS_Acc_ETc": "GS Acc ETc",
        "GS_Water_Def_Excess": "GS Water Def Excess",
        "SS_Mean_Min_Temp": "SS Mean Min Temp",
        "SS_Mean_Max_Temp": "SS Mean Max Temp",
        "SS_Mean_Temp": "SS Mean Temp",
        "SS_Mean_Wind_Spd": "SS Mean Wind Spd",
        "SS_Acc_Radiation": "SS Acc Radiation",
        "SS_Acc_Rain": "SS Acc Rain",
        "SS_Acc_GDD7": "SS Acc GDD7",
        "SS_Mean_VPD": "SS Mean VPD",
        "SS_Acc_ETc": "SS Acc ETc",
        "SS_Water_Def_Excess": "SS Water Def Excess",
        "MS_Mean_Min_Temp": "MS Mean Min Temp",
        "MS_Mean_Max_Temp": "MS Mean Max Temp",
        "MS_Mean_Temp": "MS Mean Temp",
        "MS_Mean_Wind_Spd": "MS Mean Wind Spd",
        "MS_Acc_Radiation": "MS Acc Radiation",
        "MS_Acc_Rain": "MS Acc Rain",
        "MS_Acc_GDD7": "MS Acc GDD7",
        "MS_Mean_VPD": "MS Mean VPD",
        "MS_Acc_ETc": "MS Acc ETc",
        "MS_Water_Def_Excess": "MS Water Def Excess",
        "LS_Mean_Min_Temp": "LS Mean Min Temp",
        "LS_Mean_Max_Temp": "LS Mean Max Temp",
        "LS_Mean_Temp": "LS Mean Temp",
        "LS_Mean_Wind_Spd": "LS Mean Wind Spd",
        "LS_Acc_Radiation": "LS Acc Radiation",
        "LS_Acc_Rain": "LS Acc Rain",
        "LS_Acc_GDD7": "LS Acc GDD7",
        "LS_Mean_VPD": "LS Mean VPD",
        "LS_Acc_ETc": "LS Acc ETc",
        "LS_Water_Def_Excess": "LS Water Def Excess",
    }
    return df.rename(columns=rename_map)


def merge_yield_climate_soil(
    engineered_yield: pd.DataFrame,
    seasonal_climate: pd.DataFrame,
    soil_file: str | Path,
) -> pd.DataFrame:
    """Merge engineered yield, seasonal climate, and soil-property tables."""
    soil = read_csv_robust(soil_file)
    soil.columns = [str(col).strip() for col in soil.columns]
    check_required_columns(soil, SOIL_REQUIRED_COLS, "soil file")

    engineered_yield = engineered_yield.copy()
    seasonal_climate = seasonal_climate.copy()
    soil = soil.copy()

    # Align postal-code column names before merging.
    if POSTAL_COL in seasonal_climate.columns and YIELD_POSTAL_COL not in seasonal_climate.columns:
        seasonal_climate = seasonal_climate.rename(columns={POSTAL_COL: YIELD_POSTAL_COL})

    engineered_yield[YIELD_POSTAL_COL] = standardize_postal_code(engineered_yield[YIELD_POSTAL_COL])
    seasonal_climate[YIELD_POSTAL_COL] = standardize_postal_code(seasonal_climate[YIELD_POSTAL_COL])
    soil[SOIL_POSTAL_COL] = standardize_postal_code(soil[SOIL_POSTAL_COL])

    engineered_yield[YIELD_YEAR_COL] = engineered_yield[YIELD_YEAR_COL].astype(int)
    seasonal_climate[YEAR_COL] = seasonal_climate[YEAR_COL].astype(int)

    merged = engineered_yield.merge(
        seasonal_climate,
        on=[YIELD_POSTAL_COL, YIELD_YEAR_COL],
        how="inner",
        validate="one_to_one",
    )

    merged = merged.merge(
        soil,
        on=YIELD_POSTAL_COL,
        how="left",
        validate="many_to_one",
    )

    merged = merged.sort_values([YIELD_POSTAL_COL, YIELD_YEAR_COL]).reset_index(drop=True)
    return make_publication_column_names(merged)


# =============================================================================
# Pipeline runner and command-line interface
# =============================================================================


def save_csv(df: pd.DataFrame, output_file: str | Path) -> None:
    """Save a DataFrame and print a short reproducibility message."""
    output_file = Path(output_file)
    df.to_csv(output_file, index=False)
    print(f"Saved: {output_file}  ({df.shape[0]} rows x {df.shape[1]} columns)")


def run_pipeline(args: argparse.Namespace) -> None:
    """Execute the full data-construction pipeline."""
    output_dir = make_output_dir(args.output_dir)

    print("\n[1/4] Loading daily climate data and estimating planting dates...")
    daily_climate = load_daily_climate(args.daily_climate_dir, args.daily_climate_pattern)
    planting_dates = estimate_planting_dates(daily_climate)
    save_csv(planting_dates, output_dir / "planting_date.csv")

    print("\n[2/4] Constructing seasonal agroclimatic features...")
    seasonal_climate = construct_seasonal_climate_features(daily_climate, planting_dates)
    save_csv(seasonal_climate, output_dir / "augmented_seasonal_climate.csv")

    print("\n[3/4] Encoding leakage-safe yield persistence features...")
    engineered_yield = engineer_yield_persistence_features(
        args.yield_file,
        moving_average_window=args.moving_average_window,
    )
    save_csv(engineered_yield, output_dir / "engineered_crop.csv")

    print("\n[4/4] Merging yield, climate, and soil tables...")
    merged = merge_yield_climate_soil(engineered_yield, seasonal_climate, args.soil_file)
    save_csv(merged, output_dir / args.final_output_name)

    print("\nData construction complete.")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments with publication-safe default paths."""
    parser = argparse.ArgumentParser(
        description="Construct the PEI potato yield study dataset from climate, yield, and soil CSV files."
    )
    parser.add_argument(
        "--daily-climate-dir",
        default="data_path/daily_climate",
        help="Directory containing daily climate CSV files. Default: data_path/daily_climate",
    )
    parser.add_argument(
        "--daily-climate-pattern",
        default="post_rep_stats_daily_*.csv",
        help="File pattern for daily climate CSV files. Default: post_rep_stats_daily_*.csv",
    )
    parser.add_argument(
        "--yield-file",
        default="data_path/potato_yield_agg.csv",
        help="Yield input CSV. Default: data_path/potato_yield_agg.csv",
    )
    parser.add_argument(
        "--soil-file",
        default="data_path/all_soil_Area_Weighted.csv",
        help="Postal-level soil-property CSV. Default: data_path/all_soil_Area_Weighted.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="data_path/constructed_dataset",
        help="Directory for generated outputs. Default: data_path/constructed_dataset",
    )
    parser.add_argument(
        "--moving-average-window",
        type=int,
        default=3,
        help="Number of previous years used in lagged moving average. Default: 3",
    )
    parser.add_argument(
        "--final-output-name",
        default="merged_yield_climate_soil.csv",
        help="Final merged dataset file name. Default: merged_yield_climate_soil.csv",
    )

    return parser.parse_args()


if __name__ == "__main__":
    run_pipeline(parse_args())
