# Stage-Specific Causal Machine Learning for Potato Yield Response to Water Deficit and Excess

### From observational crop–climate data to regional irrigation decision support

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Status: Research Code](https://img.shields.io/badge/status-research%20code-orange.svg)](#)

An end-to-end applied research project integrating historical potato yields, weather observations, soil properties, and causal machine learning to investigate water sensitivity in Prince Edward Island (PEI), Canada.

The project starts with a crop-yield response question, then asks a more practical one:

> **When during the growing season does water availability matter most for potato yield — and where might supplemental irrigation deserve closer investigation?**

Rather than simply predicting annual yield, the framework estimates nonlinear water–yield response curves, checks their empirical support, and translates them into geographically specific screening indicators.

**1982–2024 historical record · 0.97 t/ac held-out MAE · Mid-season −150 to −100 mm response zone**

[Key findings](#key-findings) · [Irrigation decision support](#from-dose-response-to-irrigation-decision-support) · [Methodology](#methodology) · [Reproducing the project](#reproducing-the-project)

---

## Project Overview

The project addresses four questions:

1. **When** during crop development is yield most responsive to changes in climatic water balance?
2. **How much** does the fitted yield response change across supported water-balance levels?
3. **Where** do recurrent deficits and strong estimated yield responses coincide?
4. **How reliable** are the response estimates given the limitations of observational data?

| Study at a glance | |
|---|---|
| Study area | Prince Edward Island, Canada |
| Historical period | 1982–2024 |
| Analytical panel (revised study) | 488 postal-code–year observations, 18 postal codes |
| Data | Potato yield, daily weather and soil properties |
| Exposure | Stage-specific climatic crop water balance (mm) |
| Outcome | Annual marketable potato yield (t/ac) |
| Decision output | Postal-level irrigation screening |

![Study area and postal-code regions in Prince Edward Island](figures/exploratory_data_analysis/study_area.png)

The numerical summaries on this page refer to the November 2026 revised manuscript. The repository documents the core research pipeline; revision-specific analyses are noted separately below.

The analytical panel spans four geographic groups: Northwest, Central-West, Central-East, and East. The eastern group contains one postal code in the revised analysis, so its curve is not representative of an entire eastern regional population.

---

## What This Project Demonstrates

This project is designed to demonstrate more than model fitting:

- **Environmental data engineering:** transforming daily weather into stage-specific crop-water indicators and integrating yield history and soil data.
- **Causal study design:** making the assumed relationships between water balance, antecedent conditions, management and yield explicit.
- **Reliable estimation:** checking empirical overlap, comparing outcome models, evaluating later-year performance and testing sensitivity to treatment shuffling.
- **Spatial response analysis:** estimating nonlinear dose–response curves and their marginal responses across postal codes.
- **Decision-oriented analytics:** combining historical deficit exposure with estimated responsiveness to identify locations for further investigation.

The central takeaway is:

> **Prediction estimates expected yield. Response analysis identifies when and how yield changes with water balance. Exposure–response screening identifies where further irrigation assessment may be most valuable.**

---

## Conceptual Causal Framework

A model can predict yield accurately without identifying the response to a change in water balance. To address this distinction, the study starts with an explicit causal framework informed by agronomic knowledge, temporal ordering and data-informed causal discovery.

<!-- Before publishing: export Figure 3 from the revised manuscript to the path below. This is a proposed curated figure path, not a verified existing repository file. -->
![Conceptual causal framework linking stage-specific climatic crop water balance to potato yield](figures/exploratory_data_analysis
/causal_DAG.png)

*Conceptual framework linking stage-specific climatic crop water balance to potato yield. The diagram distinguishes the target relationship, antecedent water conditions, prognostic information, and additional pathways including unobserved management processes.*

The framework distinguishes:

- **Exposure:** accumulated precipitation minus estimated crop evapotranspiration during a growth stage.
- **Outcome:** annual marketable potato yield.
- **Antecedent conditions:** pre-planting precipitation and, where relevant, earlier-stage water balance.
- **Prognostic information:** historical yield and soil properties.
- **Additional pathways:** atmospheric weather, baseline management and drainage, and weather-responsive adaptation, which may affect yield beyond the constructed exposure.

The conceptual graph makes the assumptions visible; it does not establish that all confounding is measured. Conditional support diagnostics are then used to limit interpretation of the estimated responses.

---

## Key Findings

### Mid-season is the clearest water-sensitive stage

The strongest and most consistent fitted yield response occurs during mid-season, which includes tuber initiation and bulking. Within supported ranges, predicted yield increases most rapidly as climatic water balance improves from approximately **−150 to −100 mm**, before generally flattening at less negative balances.

![Mid-season regional dose–response curves and marginal-response heatmap](figures/results/dose_response_marginal/regional_dose_response_and_marginal_return_heatmap_MS.png)

*Panel A: fitted yield across the mid-season water-balance grid. Panel B: marginal response, the estimated local change in yield per additional millimetre of climatic water balance. Positive values indicate increasing fitted yield; negative values indicate decreasing fitted yield.*

The response is nonlinear: a change of the same magnitude need not have the same fitted yield response at different starting balances.

| Growth stage | Main fitted response pattern |
|---|---|
| Early-season | Moderate, geographically variable response as negative balances approach zero |
| **Mid-season** | **Strongest and most consistent positive response around −150 to −100 mm; generally diminishes beyond this range** |
| Late-season | Weaker positive response and declining fitted yield under large positive balances |

In complementary analyses reported in the revised manuscript, six nonlinear additive specifications estimated a positive yield contrast of **1.472–1.813 t/ac** between −150 and −100 mm. Both postal-cluster and year-cluster intervals excluded zero in all six specifications. This is a separate model-based contrast, not a confidence interval for the Random Forest curves or a measured effect of applying 50 mm of irrigation.

[Early-season results](figures/results/dose_response_marginal/regional_dose_response_and_marginal_return_heatmap_ES.png) · [Late-season results](figures/results/dose_response_marginal/regional_dose_response_and_marginal_return_heatmap_LS.png)

---

## From Dose–Response to Irrigation Decision Support

A steep fitted response curve is not sufficient to identify locations where irrigation should be investigated. A location might respond strongly to deficit relief but rarely experience the relevant deficit; another might experience recurrent deficits but show a relatively modest fitted response.

The project combines two dimensions into a postal-level **risk × return** (exposure–response) screening framework:

| Dimension | Definition |
|---|---|
| Historical deficit exposure (risk) | Percentage of observed years with mid-season balance below −100 mm |
| Estimated marginal response (return) | Average fitted yield derivative over −150 to −100 mm, in t/ac/mm |

![Mid-season postal-level risk × return decision plot](figures/results/risk_return/postal_level_risk_return_decision_plot_ms.png)

*Each point represents a postal code. The reference lines at 25% historical exposure and 0.025 t/ac/mm organize the display; they are descriptive screening references, not economic or agronomic decision thresholds.*

### What the screening reveals

In the revised study's displayed screening plot, **four of five Central-East postal codes and five of seven Central-West postal codes** meet or exceed both reference values. These locations combine relatively frequent deficit exposure with a comparatively steep fitted response.

| Exposure | Fitted response | Possible follow-up |
|---|---|---|
| Higher | Higher | Prioritize field-level soil-moisture monitoring and irrigation feasibility assessment |
| Higher | Lower | Investigate other yield constraints and local economics before considering investment |
| Lower | Higher | Explore forecast-triggered assessment during unusually dry seasons |
| Lower | Lower | Lower relative screening opportunity under the selected references |

### Example: why exposure alone is not enough

Two postal codes in Central-West illustrate how the two-dimensional screening can change the interpretation:

| Postal code | Historical deficit exposure | Estimated marginal response (t/ac/mm) |
|---|---:|---:|
| C0B 1X0 | ~47% | ~0.046 |
| C0B 1L0 | ~56% | ~0.018 |

C0B 1L0 experiences the relevant deficit more frequently, but C0B 1X0 has the steeper fitted response. Combining both quantities highlights C0B 1X0 as a candidate for closer assessment that an exposure-only ranking might overlook.

> **The value of the framework is not to prescribe irrigation, but to identify where additional field measurements, irrigation trials and economic assessments may have the greatest value.**

The plot is not a calibrated probability of crop loss, a profitability model, an irrigation schedule, or a direct estimate of applied-irrigation effectiveness.

---

## Model Evaluation and Robustness

### Random Forest achieved the strongest later-year predictive performance

Four outcome-model families were compared using development-period model selection and temporal evaluation on 2017–2024.

| Outcome model | MAE (t/ac) | RMSE (t/ac) | R² |
|---|---:|---:|---:|
| Ridge regression | 1.83 | 2.25 | 0.096 |
| **Random Forest** | **0.97** | **1.30** | **0.698** |
| XGBoost | 1.30 | 1.75 | 0.457 |
| CatBoost | 1.36 | 1.78 | 0.437 |

Random Forest was selected using development-period cross-validation. Its held-out prediction results support its use as an outcome model, but predictive accuracy alone does not validate causal effects. Yield-history inputs are updated with earlier observed yields, so this is sequential temporal evaluation rather than a fixed eight-year-ahead forecast.

---

### Shuffling the treatment substantially weakens the mid-season response

To investigate whether the fitted response is sensitive to the original treatment alignment, climatic water-balance values were shuffled within postal codes and the outcome model was refitted.

| Mid-season diagnostic | Median postal-level response span |
|---|---:|
| Observed treatment | 1.68 t/ac |
| Within-postal shuffled treatment | 0.48 t/ac |
| Reduction in span | **71%** |

Mid-season produced the largest observed-versus-shuffled separation among the three stages. This suggests that its fitted response contains treatment-aligned predictive structure, rather than being entirely insensitive to the original treatment assignments.

The diagnostic does not establish exchangeability, rule out unmeasured confounding, or independently validate causal identification.

---

## Exploring Soil-Related Response Heterogeneity (Exploratory)

Yield sensitivity may differ between locations because of persistent site conditions, including soil texture, water retention and other soil properties.

The repository includes an exploratory analysis relating soil properties to postal-level fitted response-curve indicators using Spearman rank correlations.

![Mid-season soil-property and response-curve indicator associations](figures/results/soil_heterogeneity/soil_curve_heterogeneity_spearman_heatmap_MS.png)

This provides hypotheses for field investigation into why response curves differ. The associations are descriptive and do not identify causal effects of soil properties or demonstrate treatment-effect modification by themselves.

---

## Methodology

### Study design and exposure construction

The observational unit is a postal-code–year. For each stage, the continuous exposure is defined as:

```text
Climatic crop water balance (mm) = accumulated precipitation − calculated crop evapotranspiration
```

Negative values indicate a climatic deficit; positive values indicate a climatic surplus. This is a weather-derived balance, not measured root-zone water storage or applied irrigation.

The seasonal windows documented by the repository are:

| Internal code | Figure label | Seasonal window |
|---|---|---|
| `SS` | Early-season (`ES`) | Estimated planting date to June 30 |
| `MS` | Mid-season (`MS`) | July 1 to August 15 |
| `LS` | Late-season (`LS`) | August 16 to September 30 |

Development-period model selection uses 1982–2016 observations; 2017–2024 is reserved for sequential temporal evaluation. The revised manuscript reports refitting the selected specification to the full eligible dataset for final response estimation; the repository workflow below documents the original code interfaces.

[Complete feature definitions and units (PDF)](supplementary/Supplementary_Materials_Complete_Feature_List.pdf) · [Water-balance distributions by region](figures/exploratory_data_analysis/stage_water_def_excess_grouped_boxplot_by_region.png) · [Yield distributions by region](figures/exploratory_data_analysis/yield_boxplot_by_region.png)

### Analytical workflow

```text
Daily climate + historical yield + soil properties
                         ↓
Crop-water feature engineering and yield-history encoding
                         ↓
Graph-guided adjustment and prognostic covariate selection
                         ↓
Generalized propensity score / conditional support diagnostics
                         ↓
Random Forest S-learner + temporal evaluation
                         ↓
Dose–response estimation + treatment-shuffling diagnostic
                         ↓
Curve smoothing and marginal-response analysis
                         ↓
Postal-level exposure–response screening + soil associations
```

<details>
<summary>Detailed pipeline stages and generated outputs</summary>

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
- exports the final season-specific `Z` table.

**Primary outputs**

```text
outputs/causal_design/{STAGE}/{STAGE}_final_Z.csv
outputs/causal_design/{STAGE}/{STAGE}_final_dag_edges.csv
outputs/causal_design/{STAGE}/{STAGE}_final_dag.png
```

### 3. Positivity diagnostics and trimming

`positivity_diagnostics_trimming.py`

The script estimates

`r(t,z) = f(T = t | Z = z)` (conditional treatment density)

using out-of-sample treatment predictions and a kernel density estimate of treatment residuals. It then computes interval-based support probabilities and applies the own-bin and local-support trimming rule.

**Primary outputs**

```text
outputs/positivity/{STAGE}/{STAGE}_trimmed_slearner_payload.csv
outputs/positivity/{STAGE}/{STAGE}_gps_distribution_before_after.png
outputs/positivity/{STAGE}/{STAGE}_retention_by_decile.csv
```

The S-learner payload contains the identifiers, selected `Z` variables, treatment, and outcome, without GPS values or weights.

### 4. Random Forest S-learner estimation

`s_learner_rf_estimation.py`

The model approximates

`E[Y | T, Z]`

using a Random Forest regressor. Postal-code GroupKFold is used for out-of-fold evaluation, after which the final estimator is fitted on the overlap-qualified training observations.

Postal-level curves are generated over 42 equally spaced treatment values. For each postal code, `Z` is fixed at its within-postal-code mean. The original workflow also reports approximate out-of-fold residual bands; these are not causal confidence intervals. The revised study additionally qualifies local interpretation using retained postal-specific exposure ranges.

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

`dŶ/dT` at each treatment-grid value.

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

</details>

---

## Repository Structure

```text
potato-causal-ml/
├── README.md
├── .gitignore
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
├── requirements/
│   ├── requirements_causal_design.txt
│   ├── requirements_positivity.txt
│   ├── requirements_s_learner_rf.txt
│   ├── requirements_placebo_refutation.txt
│   ├── requirements_dose_response_analysis.txt
│   ├── requirements_risk_return.txt
│   └── requirements_soil_heterogeneity.txt
├── data_path/                      # expected inputs and intermediate dataset
│   ├── daily_climate/
│   ├── potato_yield_agg.csv         # restricted input; not distributed
│   ├── all_soil_Area_Weighted.csv
│   ├── postal_grouped.csv
│   ├── merged_yield_climate_soil.csv
│   └── causal_candidates/
│       ├── candidate_Z_SS.csv
│       ├── candidate_Z_MS.csv
│       └── candidate_Z_LS.csv
├── outputs/                        # generated by the analysis scripts
│   ├── causal_design/
│   ├── positivity/
│   ├── s_learner_rf/
│   ├── placebo_refutation/
│   ├── dose_response_analysis/
│   ├── risk_return/
│   └── soil_heterogeneity/
├── supplementary/
│   └── Supplementary_Materials_Complete_Feature_List.pdf
└── figures/
    ├── causal_framework/            # add curated manuscript figure here
    │   └── conceptual_causal_framework.png
    ├── exploratory_data_analysis/
    │   ├── study_area.png
    │   ├── stage_water_def_excess_grouped_boxplot_by_region.png
    │   └── yield_boxplot_by_region.png
    └── results/
        ├── dose_response_marginal/
        │   ├── regional_dose_response_and_marginal_return_heatmap_ES.png
        │   ├── regional_dose_response_and_marginal_return_heatmap_MS.png
        │   └── regional_dose_response_and_marginal_return_heatmap_LS.png
        ├── risk_return/
        │   └── postal_level_risk_return_decision_plot_ms.png
        └── soil_heterogeneity/
            └── soil_curve_heterogeneity_spearman_heatmap_MS.png
```

Generated outputs are generally excluded from version control unless required for published results. The curated figures and supplementary feature documentation provide an accessible overview of the study.

---

## Reproducing the Project

The commands below reproduce the documented repository pipeline when the required inputs are available. The headline results also draw on the November 2026 revised manuscript; complementary additive-model analyses and other revision-specific sensitivity analyses are not represented by the documented script list. Exact reproduction of those results requires the matching analysis code and data version.

### Clone the repository

```bash
git clone https://gitlab.com/April.Wu/stage-specific-causal-machine-learning-for-potato-yield-response-to-water-deficit-and-excess.git
cd stage-specific-causal-machine-learning-for-potato-yield-response-to-water-deficit-and-excess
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

<details>
<summary>Expected input schemas</summary>

### Expected Inputs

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

</details>

---

### Running the Pipeline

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

## Technical Stack

```text
Python · pandas · NumPy · scikit-learn
Random Forest · DoWhy · PC causal discovery
Kernel density estimation · Savitzky–Golay smoothing
Graphviz · Matplotlib · Spearman rank correlation
```

---

## Analytical Boundaries

### Climatic water balance is not applied irrigation

The exposure excludes soil-water storage and does not measure irrigation application. Different weather combinations can yield the same balance; an additional millimetre of climatic balance cannot automatically be interpreted as an additional millimetre of irrigation.

### Causal interpretation is conditional on assumptions

Graph-guided adjustment, overlap diagnostics, prediction evaluation and treatment shuffling address different methodological concerns. They do not establish the absence of unmeasured confounding or guarantee consistency or absence of interference. Management histories and field-level irrigation are not directly observed.

### Empirical overlap limits interpretation

The estimated curves are intended for supported treatment ranges and representative postal profiles. Training-sample trimming alone does not guarantee support at every counterfactual grid value. Representative-profile curves are not the same as population-average treatment effects.

### Screening is not optimization

The marginal responses and reference lines support comparative regional screening, not a prescribed irrigation dose, universal threshold, investment return, or field-level recommendation. Field measurements, local water availability, infrastructure costs and agronomic trials are needed before implementation.

### Model diagnostics are not causal uncertainty intervals

Held-out errors measure predictive performance. Residual bands and placebo diagnostics do not quantify full causal uncertainty; complementary manuscript intervals apply only to their specified models and retained samples.

---

## Data Availability

Raw yield is subject to data-sharing restrictions and is not distributed in this repository. The scripts document the expected input structure, while curated figures and feature documentation allow the analysis to be examined without access to restricted raw yield records.

---

## Citation

Associated manuscript: *Stage-specific climatic water balance and potato yield: An overlap-qualified framework for regional irrigation screening*.

Pei-yu Wu, Dania Tamayo-Vera, Morteza Mesbah, and Stephen Chen.

Publication and DOI details will be added when available. Until then, cite this repository as research software using its URL and, where available, a version tag or archived release DOI.

---

## Authors

- **April Peiyu Wu** - Initial work - York University - aprilwu@yorku.ca
- **Dania Tamayo-Vera** - Research Lead - University of Prince Edward Island - dtamayovera@upei.ca
- **Morteza Mesbah** - Research Lead - Agriculture and Agri-Food Canada - morteza.mesbah@AGR.GC.CA
- Additional contributions by **Stephen Chen** - York University - sychen@yorku.ca

For questions, reproducibility issues, or collaboration enquiries, open a GitLab issue or contact the corresponding author.

---

## Acknowledgments
This work was supported by Agriculture and Agri-Food Canada, and York University.

## Copyright

© His Majesty the King in Right of Canada, as represented by the Minister of Agriculture and Agri-Food Canada, 2026.

This repository contains research code developed as part of an Agriculture and Agri-Food Canada (AAFC)-funded project.

