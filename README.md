# JUCO v2: Path-Conditional Fuzzy Routing and Conformal Adaptive Gating

Code and verified aggregate results for **JUCO v2** (*Path-Conditional Fuzzy Routing and Conformal Adaptive Gating Resolve Silent Overconfidence Under Informative Missingness*, Chowdhury, Kumari, and Tripathi).

> **Legacy v1 Archive:** The original v1.0 codebase is preserved untouched on branch [`legacy-v1`](https://github.com/Avoy01/JUCO/tree/legacy-v1).

## Overview

In electronic health records (EHRs), laboratory and physiological measurements are often Missing Not At Random (MNAR): healthy patients undergo fewer invasive assays than critically ill patients. Standard gradient-boosted decision trees (GBDTs) learn default missing-value split directions toward low-risk leaves, creating **Silent Overconfidence** when clinical panels are delayed or absent during deployment or hospital transfer.

JUCO v2 resolves this failure through a strictly fold-internal, four-phase framework implemented in `juco_v2/`:

1. **Phase 0 (Fold-Internal Robust Scaling & Schema Construction):** Patient-disjoint 5-fold cross-validation (`60%` train, `15%` validation, `15%` calibration-1, `10%` calibration-2) with fold-internal median/IQR scaling and 214 harmonized clinical features across 32 vitals and laboratories.
2. **Phase 1 (Unbiased Same-Analyte-Excluded CQR Imputation):** LightGBM quantile regressors trained without mortality class weights (`w_i = 1`), strictly excluding sibling columns of the same analyte and calibrated via Conformalized Quantile Regression (CQR) on `D_cal1` for finite-sample 90% coverage (`0.901` empirical PICP on masked analytes).
3. **Phase 2 & 3 (Asymmetric Fuzzy Representation & Parallel Fuzzy Decision Forest):** Skewness-preserving asymmetric trapezoids routed through a Numba-accelerated parallel axis-aligned Fuzzy Decision Forest using scale-invariant core-referenced sigmoid gates for uncertain features and exact crisp routing for observed/binary features.
4. **Phase 4 (Depth-Weighted Routing Entropy, Conformal Adaptive Fusion & Gate-2 Deferral):** Extracts `DW-U_route` in a single forward pass to (a) dynamically blend a high-discrimination crisp base model with the fuzzy forest (`Adapt-DW[q70_q98]`) and (b) raise a finite-sample-calibrated Gate-2 clinical deferral alert when high-impact splits lose evidence.

## Headline Verified Results (5-Fold Patient-Disjoint CV & External Transfer)

| Evaluation Regime | Metric | `Adapt-DW (LGBM+JUCO)` | `JUCO-v2 (-W)` | `TunedLightGBM` | `MICE+XGBoost` | `CatBoost VE` |
|---|---|---:|---:|---:|---:|---:|
| **MIMIC-IV Clean** (`N = 73,908`) | AUROC | **0.8693** | 0.8484 | 0.8705 | 0.8675 | 0.8705 |
| **MIMIC-IV MNAR 50%** | ECE (lower better) | **0.0389** | 0.0366 | 0.2130 | 0.0145 | 0.2036 |
| **MIMIC-IV Drop ABG+Liver+Coag** | Panel OOD AUROC | **0.7694** | **0.7694** | 0.4494 | 0.4643 | 0.4139 |
| **Zero-Shot MIMIC -> eICU** (`N = 130,853`, Raw) | AUROC / ECE | 0.8180 / 0.0211 | 0.8152 / 0.0226 | 0.7885 / 0.0389 | **0.8342** / 0.0314 | 0.8165 / 0.0382 |
| **Zero-Shot eICU Matched 10.64% Coverage** | Retained AUROC / ECE | 0.8617 / 0.0110 | 0.8612 / **0.0085** | 0.6989* / 0.0258* | 0.8108† / 0.0738† | 0.7294 / 0.0213 |
| **eICU Renal+Hematology Dropout** | Panel OOD AUROC | **0.9746** | **0.9746** | 0.4090* | N/A | 0.4618 |

*\*5-Seed LightGBM Ensemble; †MICE+XGBoost augmented with Gain-Importance-Weighted CQR (`Gate-C2`). Full 5-fold mean ± SD tables and Holm-Bonferroni significance tests are in `results/`.*

## Repository Structure

```text
juco_v2/                     Core Python package (ETL, splitting, CQR, fuzzy forest, abstention, baselines, metrics)
tests/
  test_juco_v2.py            Unit and regression suite (zero leakage, edge cases, tie consistency, CQR PICP, Dual-Gate)
scripts/
  run_stage3a.py             ETL parity audit (MIMIC-IV vs. eICU) and Fold 1 verification
  run_stage3b.py             Master 5-fold MIMIC-IV, MNAR/Panel stress tests, Zero-Shot eICU, and 5-fold eICU CV
  run_stage3c_patch.py       Complete A0-A6 ablations, CQR vs. raw quantile PICP, and eICU observed-panel/Renal+Heme OOD
  run_input_gate_audit.py    Static input-space CQR gates (Gate-A/B/C1/C2/C2-T) & baseline-risk confounder audit
  run_adaptive_fusion.py     Routing-entropy-gated adaptive fusion, matched-coverage eICU, and synthetic Theorem 1-2 check
  run_jbi_stats.py           5-fold adaptive fusion parity, schedule sensitivity, and Holm-Bonferroni paired bootstrap suite
  make_jbi_figures.py        Regenerates publication figures (PDF + 300 DPI PNG) from aggregate CSVs in results/
  make_jbi_tables.py         Regenerates booktabs LaTeX tables from aggregate CSVs in results/
results/                     Aggregate summary CSVs only (zero patient-level records or checkpoints)
```

## Installation

Python 3.10+ is recommended:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Verify the installation and core mathematical invariants without requiring clinical datasets:

```bash
pytest tests/test_juco_v2.py -v
```

## PhysioNet Clinical Data Setup

MIMIC-IV and eICU require credentialed access via PhysioNet and are never redistributed in this repository:

- **MIMIC-IV v2.2:** https://physionet.org/content/mimiciv/2.2/
- **eICU Collaborative Research Database v2.0:** https://physionet.org/content/eicu-crd/2.0/

Place the downloaded gzipped CSV files under the repository root (or point `JUCO_DATA_ROOT` to your data directory):

```text
mimic-iv/hosp/{admissions,patients,labevents}.csv.gz
mimic-iv/icu/{icustays,chartevents}.csv.gz
eicu/{patient,lab,vitalPeriodic}.csv.gz
```

*Note:* The local eICU extraction uses `vitalPeriodic.csv.gz` (invasive arterial blood pressure), documented explicitly in `juco_v2/config.py` and `results/stage3a/etl_parity_audit.csv`.

## Reproducing Experiments, Figures, and Tables

### 1. Regenerate figures and tables directly from committed aggregate CSVs (no clinical data needed)

```bash
python scripts/make_jbi_figures.py   # Writes PDF + PNG figures to outputs/figures/
python scripts/make_jbi_tables.py    # Writes booktabs LaTeX tables to outputs/tables/
```

### 2. Run the full end-to-end clinical benchmark pipeline (requires PhysioNet files)

```bash
python scripts/run_stage3a.py
python scripts/run_stage3b.py --part all
python scripts/run_stage3c_patch.py --part all
python scripts/run_input_gate_audit.py
python scripts/run_adaptive_fusion.py
python scripts/run_jbi_stats.py
```

## License & Citation

Released under the MIT License (`LICENSE`). See `CITATION.cff` for citation metadata.
