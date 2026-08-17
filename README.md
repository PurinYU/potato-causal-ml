# Stage-Specific Causal Machine Learning for Potato Yield Response to Water Deficit and Excess

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Status: Research Code](https://img.shields.io/badge/status-research%20code-orange.svg)](#)


> **A reproducible causal machine-learning pipeline for estimating stage-specific potato-yield responses to water deficit and excess, diagnosing empirical overlap, and translating dose–response estimates into irrigation decision-support indicators.**

This repository contains the analysis code for a study of potato production in Prince Edward Island (PEI), Canada. The workflow integrates climate and crop feature construction, causal graph development, generalized propensity score diagnostics, Random Forest S-learner estimation, placebo refutation, marginal-response analysis, postal-level irrigation risk–return assessment, and soil-related heterogeneity analysis.

The observational unit is a **postal-code–year**. The continuous treatment is seasonal crop water deficit/excess in millimetres, and the outcome is annual potato yield in tonnes per acre.

---

## Research Objective

The study evaluates how potato yield responds to water availability during distinct growth stages and identifies treatment ranges where reducing water deficit is associated with the greatest predicted yield return.

The framework addresses four related questions:

1. Which variables must be adjusted for to estimate stage-specific causal dose–response relationships?
2. Which observed treatment–covariate combinations have adequate empirical support?
3. How does predicted yield change across the seasonal water deficit/excess range?
4. How can estimated marginal returns be combined with observed exposure frequency and soil heterogeneity to support irrigation planning?

---

## Key Features

- **Integrated study-dataset construction**
  - weather-based planting-date estimation;
  - FAO-56 Penman–Monteith reference evapotranspiration;
  - GDD7-based crop coefficients and crop evapotranspiration;
  - stage-specific water deficit/excess;
  - leakage-safe lagged yield features;
  - postal-level soil-property integration.

- **Causal design and adjustment-set identification**
  - PC causal discovery;
  - agronomic and temporal prior constraints;
  - final directed acyclic graph export;
  - DoWhy backdoor-adjustment-set enumeration;
  - distinction between confounders and prognostic covariates.

- **Continuous-treatment positivity diagnostics**
  - out-of-sample treatment prediction;
  - residual kernel density estimation;
  - interval-based conditional support probabilities;
  - own-bin and local-neighbourhood support trimming.

- **Random Forest S-learner estimation**
  - postal-code GroupKFold evaluation;
  - temporal training and held-out test periods;
  - 42-point global treatment grid;
  - postal-specific representative covariate profiles;
  - approximate out-of-fold residual bands.

- **Causal robustness and interpretation**
  - within-postal-code placebo treatment shuffling;
  - observed-versus-placebo flatness metrics;
  - Savitzky–Golay curve smoothing;
  - postal and regional marginal-return estimates;
  - irrigation risk–return decision plots;
  - soil–response Spearman association heatmaps.

---

## Study Design

### Units, treatment, and outcome

| Component | Definition |
|---|---|
| Unit of observation | Postal code × year |
| Outcome | `Yield t/ac` |
| Early-season treatment | `SS Water Def Excess` |
| Mid-season treatment | `MS Water Def Excess` |
| Late-season treatment | `LS Water Def Excess` |
| Treatment unit | Millimetres |
| Training period | 1982–2016 |
| Held-out evaluation period | 2017–2024 |
| Grouping variable | `PostalCode` |

### Seasonal windows used in the code

| Internal code | Figure label | Seasonal window |
|---|---|---|
| `SS` | Early-season (`ES`) | Estimated planting date to June 30 |
| `MS` | Mid-season (`MS`) | July 1 to August 15 |
| `LS` | Late-season (`LS`) | August 16 to September 30 |

The internal code `SS` is retained for compatibility with the original data columns, while figures and manuscript text may display this stage as **Early-season (ES)**.

---

## Pipeline Architecture

### 1. Study-dataset construction

`construct_study_dataset.py`

The script:

- reads postal-level daily climate files;
- estimates planting dates;
- constructs growing-season and stage-specific climate variables;
- calculates GDD7, vapour pressure deficit, ET0, ETc, and water deficit/excess;
- converts yield units;
- creates prior-year yield and lagged three-year moving-average features;
- merges yield, climate, and soil properties.

**Primary output**

```text
data_path/merged_yield_climate_soil.csv
```

### 2. Causal design and adjustment set

`causal_design_adjustment.py`

The script:

- runs PC causal discovery;
- enforces temporal and agronomic prior constraints;
- exports the learned partially directed graph and final DAG;
- enumerates valid backdoor adjustment sets with DoWhy;
- classifies covariates by causal role;
- exports the final season-specific \(Z\) table.

**Primary outputs**

```text
outputs/causal_design/{STAGE}/{STAGE}_final_Z.csv
outputs/causal_design/{STAGE}/{STAGE}_final_dag_edges.csv
outputs/causal_design/{STAGE}/{STAGE}_final_dag.png
```

### 3. Positivity diagnostics and trimming

`positivity_diagnostics_trimming.py`

The script estimates

\[
r(t,z)=f_{T\mid Z}(t\mid z)
\]

using out-of-sample treatment predictions and a kernel density estimate of treatment residuals. It then computes interval-based support probabilities and applies the own-bin and local-support trimming rule.

**Primary outputs**

```text
outputs/positivity/{STAGE}/{STAGE}_trimmed_slearner_payload.csv
outputs/positivity/{STAGE}/{STAGE}_gps_distribution_before_after.png
outputs/positivity/{STAGE}/{STAGE}_retention_by_decile.csv
```

The S-learner payload contains the identifiers, selected \(Z\) variables, treatment, and outcome, without GPS values or weights.

### 4. Random Forest S-learner estimation

`s_learner_rf_estimation.py`

The model approximates

\[
\mathbb{E}[Y\mid T,Z]
\]

using a Random Forest regressor. Postal-code GroupKFold is used for out-of-fold evaluation, after which the final estimator is fitted on the overlap-qualified training observations.

Postal-level curves are generated over 42 equally spaced treatment values. For each postal code, \(Z\) is fixed at its within-postal-code mean.

**Primary outputs**

```text
outputs/s_learner_rf/{STAGE}/{STAGE}_rf_postal_dose_response_curves.csv
outputs/s_learner_rf/{STAGE}/{STAGE}_rf_training_oof_predictions.csv
outputs/s_learner_rf/{STAGE}/{STAGE}_rf_test_predictions.csv
outputs/s_learner_rf/{STAGE}/{STAGE}_rf_evaluation_summary.json
outputs/s_learner_rf/{STAGE}/{STAGE}_rf_slearner_model.joblib
```

### 5. Placebo refutation

`rf_placebo_refutation.py`  
`compare_placebo_curves.py`

The seasonal treatment is randomly shuffled within postal codes, preserving postal membership and the marginal treatment distribution while disrupting the original treatment–outcome association. The placebo S-learner is then refitted on the shuffled treatment.

The comparison script evaluates observed and placebo curves over the complete exported treatment grid.

**Primary outputs**

```text
outputs/placebo_refutation/{STAGE}/{STAGE}_rf_placebo_postal_dose_response_curves.csv
outputs/placebo_refutation/{STAGE}/comparison/{STAGE}_real_vs_placebo_flatness_postal_metrics.csv
outputs/placebo_refutation/{STAGE}/comparison/{STAGE}_real_vs_placebo_flatness_summary.csv
outputs/placebo_refutation/{STAGE}/comparison/{STAGE}_real_vs_placebo_flatness_comparison.png
```

### 6. Smoothing and marginal-return analysis

`dose_response_marginal_analysis.py`

The script applies a Savitzky–Golay filter to each postal-level dose–response curve and estimates marginal return as the numerical derivative of the smoothed curve:

\[
\left.\frac{d\hat{Y}}{dT}\right|_{t=t_k}.
\]

It also aggregates smoothed postal curves to regions and produces a regional marginal-return heatmap.

**Primary outputs**

```text
outputs/dose_response_analysis/{STAGE}/{STAGE}_postal_smoothed_marginal_returns.csv
outputs/dose_response_analysis/{STAGE}/{STAGE}_postal_marginal_return_summary.csv
outputs/dose_response_analysis/{STAGE}/{STAGE}_regional_smoothed_curves_marginal_returns.csv
outputs/dose_response_analysis/{STAGE}/{STAGE}_regional_dose_response_and_marginal_return_heatmap.png
```

### 7. Postal-level irrigation risk–return analysis

`risk_return_postal_analysis.py`

The plot combines:

- the observed percentage of postal-years at or below a stage-specific water threshold; and
- the average estimated marginal return within a selected treatment range.

**Primary outputs**

```text
outputs/risk_return/{STAGE}/{STAGE}_postal_level_risk_return_summary.csv
outputs/risk_return/{STAGE}/{STAGE}_postal_level_risk_return_decision_plot.png
outputs/risk_return/{STAGE}/{STAGE}_postal_level_risk_return_report.json
```

### 8. Soil-related response heterogeneity

`soil_heterogeneity_analysis.py`

The script extracts postal-level curve indicators and estimates Spearman rank associations between those indicators and postal-level soil properties.

**Primary outputs**

```text
outputs/soil_heterogeneity/{STAGE}/{STAGE}_postal_curve_response_indicators.csv
outputs/soil_heterogeneity/{STAGE}/{STAGE}_soil_response_associations_long.csv
outputs/soil_heterogeneity/{STAGE}/{STAGE}_soil_response_association_heatmap.png
```

---

## Repository Structure


```text
potato-causal-ml/
├── README.md
├── .gitignore
│
├── scripts/
│   ├── construct_study_dataset.py
│   ├── causal_design_adjustment.py
│   ├── positivity_diagnostics_trimming.py
│   ├── s_learner_rf_estimation.py
│   ├── rf_placebo_refutation.py
│   ├── compare_placebo_curves.py
│   ├── dose_response_marginal_analysis.py
│   ├── risk_return_postal_analysis.py
│   └── soil_heterogeneity_analysis.py
│
├── requirements/
│   ├── requirements_causal_design.txt
│   ├── requirements_positivity.txt
│   ├── requirements_s_learner_rf.txt
│   ├── requirements_placebo_refutation.txt
│   ├── requirements_dose_response_analysis.txt
│   ├── requirements_risk_return.txt
│   └── requirements_soil_heterogeneity.txt
│
├── data_path/
│   ├── daily_climate/
│   ├── potato_yield_agg.csv
│   ├── all_soil_Area_Weighted.csv
│   ├── postal_grouped.csv
│   ├── merged_yield_climate_soil.csv
│   └── causal_candidates/
│       ├── candidate_Z_SS.csv
│       ├── candidate_Z_MS.csv
│       └── candidate_Z_LS.csv
│
└── outputs/
│    ├── causal_design/
│    ├── positivity/
│    ├── s_learner_rf/
│    ├── placebo_refutation/
│    ├── dose_response_analysis/
│    ├── risk_return/
│    └── soil_heterogeneity/
│    
├── supplementary/ 
│ └── Supplementary_Materials_Complete_Feature_List.pdf 
│ 
├── figures/ 
    ├── exploratory_data_analysis/
    │ ├── study_area.png 
    │ ├── stage_water_def_excess_grouped_boxplot_by_region.png 
    │ └── yield_boxplot_by_region.png 
    │ 
    └── results/ 
       ├── dose_response_marginal/ 
       │ ├── regional_dose_response_and_marginal_return_heatmap_ES.png 
       │ ├── regional_dose_response_and_marginal_return_heatmap_MS.png 
       │ └── regional_dose_response_and_marginal_return_heatmap_LS.png 
       │ 
       ├── risk_return/ 
       │ └── postal_level_risk_return_decision_plot_ms.png 
       │ 
       └── soil_heterogeneity/ 
           └── soil_curve_heterogeneity_spearman_heatmap_MS.png 

    
```
Generated outputs should generally be excluded from version control unless they are required to reproduce published tables or figures.
Supplementary and visual materials

### Supplementary and visual materials
The curated repository includes:

- Complete feature documentation
`supplementary/Supplementary_Materials_Complete_Feature_List.pdf`
- **Exploratory data analysis**
  - study-area and postal-region map;
  - stage-specific water deficit/excess distributions by region;
  - annual potato-yield distributions by region.
- **Dose–response and marginal-return results**
  - early-season regional dose–response and marginal-return heatmap;
  - mid-season regional dose–response and marginal-return heatmap;
  - late-season regional dose–response and marginal-return heatmap.
- **Irrigation decision support**
  - mid-season postal-level risk × return decision plot.
- **Soil-response heterogeneity**
  - soil-property versus response-curve indicator Spearman correlation heatmap.
---

## Installation

### Clone the repository

```bash
git clone <YOUR_GITLAB_REPOSITORY_URL>
cd <YOUR_REPOSITORY_NAME>
```

### Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Linux or macOS:

```bash
source .venv/bin/activate
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Install dependencies

The repository uses stage-specific requirement files. Install all dependencies with:

```bash
pip install -r requirements/requirements_causal_design.txt
pip install -r requirements/requirements_positivity.txt
pip install -r requirements/requirements_s_learner_rf.txt
pip install -r requirements/requirements_placebo_refutation.txt
pip install -r requirements/requirements_dose_response_analysis.txt
pip install -r requirements/requirements_risk_return.txt
pip install -r requirements/requirements_soil_heterogeneity.txt
```

Graph rendering additionally requires the Graphviz system executable. Installing the Python `graphviz` package alone is not sufficient for PNG rendering.

---

## Expected Inputs

### Daily climate files

Each daily climate CSV is expected to contain:

```text
PostZIP
Date
Year
Min Temp (°C)
Max Temp (°C)
Mean Temp (°C)
Wind Spd (m/s)
Global Radiation (MJ/m²)
Precip. Amount (mm)
Rel Hum (%)
```

### Potato-yield file

```text
PostalCode
Year
Act_Yield
```

`Act_Yield` is converted from hundredweight per acre to tonnes per acre inside the data-construction script.

### Soil-property file

The soil table must contain:

```text
PostalCode
```

plus the postal-level soil variables used in the study, such as:

```text
COFRAG
VFSAND
TSAND
TSILT
TCLAY
CEC
KP0
KP1500
BD
AWC
```

### Candidate adjustment-set files

Each stage-specific candidate file should be located at:

```text
data_path/causal_candidates/candidate_Z_{STAGE}.csv
```

and contain columns such as:

```text
controls
outcome_causes
```

### Postal grouping file

```text
Postal Code
Group
```

The expected group labels are:

```text
Region A
Region B
Region C
Region D
```

Figures display these as:

```text
NW
CW
CE
Region East
```

---

## Running the Pipeline

Run commands from the repository root.

### Step 1: Construct the study dataset

The explicit `--output-dir data_path` option aligns the final output with all downstream defaults.

```bash
python scripts/construct_study_dataset.py \
    --daily-climate-dir data_path/daily_climate \
    --yield-file data_path/potato_yield_agg.csv \
    --soil-file data_path/all_soil_Area_Weighted.csv \
    --output-dir data_path
```

### Steps 2–8: Run one seasonal treatment

Example for the mid-season treatment:

```bash
python scripts/causal_design_adjustment.py --season MS
python scripts/positivity_diagnostics_trimming.py --season MS
python scripts/s_learner_rf_estimation.py --season MS
python scripts/rf_placebo_refutation.py --season MS
python scripts/compare_placebo_curves.py --season MS
python scripts/dose_response_marginal_analysis.py --stage MS
python scripts/risk_return_postal_analysis.py --stage MS
python scripts/soil_heterogeneity_analysis.py --stage MS
```

Replace `MS` with `SS` or `LS` to run another treatment stage.

### Run all three stages on Linux or macOS

```bash
for STAGE in SS MS LS; do
    python scripts/causal_design_adjustment.py --season "$STAGE"
    python scripts/positivity_diagnostics_trimming.py --season "$STAGE"
    python scripts/s_learner_rf_estimation.py --season "$STAGE"
    python scripts/rf_placebo_refutation.py --season "$STAGE"
    python scripts/compare_placebo_curves.py --season "$STAGE"
    python scripts/dose_response_marginal_analysis.py --stage "$STAGE"
    python scripts/risk_return_postal_analysis.py --stage "$STAGE"
    python scripts/soil_heterogeneity_analysis.py --stage "$STAGE"
done
```

### Run all three stages in Windows PowerShell

```powershell
$stages = @("SS", "MS", "LS")

foreach ($stage in $stages) {
    python scripts/causal_design_adjustment.py --season $stage
    python scripts/positivity_diagnostics_trimming.py --season $stage
    python scripts/s_learner_rf_estimation.py --season $stage
    python scripts/rf_placebo_refutation.py --season $stage
    python scripts/compare_placebo_curves.py --season $stage
    python scripts/dose_response_marginal_analysis.py --stage $stage
    python scripts/risk_return_postal_analysis.py --stage $stage
    python scripts/soil_heterogeneity_analysis.py --stage $stage
}
```

Each script supports additional command-line options:

```bash
python scripts/<SCRIPT_NAME>.py --help
```

---





---

## Data Availability

Raw yield is subject to data-sharing restrictions and therefore is not distributed in this repository.

---

## Citation

Citation information should be updated when the associated article is published.

```bibtex
@article{replace_with_citation_key,
  title   = {REPLACE WITH ARTICLE TITLE},
  author  = {REPLACE WITH AUTHOR LIST},
  journal = {REPLACE WITH JOURNAL},
  year    = {2026},
  doi     = {REPLACE WITH DOI},
  url     = {REPLACE WITH GITLAB REPOSITORY URL}
}
```

Until then, the repository can be cited as research software using the repository URL and a version tag or archived release DOI.

---

## Authors

- **April Peiyu Wu** - Initial work - York University - aprilwu@yourku.ca
- **Dania Tamayo-Vera** - Research Lead - Univ ersity of Prince Edward Island - dtamayovera@upei.ca
- **Morteza Mesbah** - Research Lead - Agriculture and Agri-Food Canada - morteza.mesbah@AGR.GC.CA
- Additional contributions by **Stephen Chen** - York University - sychen@yorku.ca

For questions, reproducibility issues, or collaboration enquiries, open a GitLab issue or contact the corresponding author.

---

## Acknowledgments
This work was supported by Agriculture and Agri-Food Canada, and York University.

## Copyright

© His Majesty the King in Right of Canada, as represented by the Minister of Agriculture and Agri-Food Canada, 2026.

This repository contains research code developed as part of an Agriculture and Agri-Food Canada (AAFC)-funded project.

