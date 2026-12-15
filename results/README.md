# Aggregate Summary Results

This directory contains **aggregate summary tables only** (cohort medians/IQRs, 5-fold cross-validation means/standard deviations, out-of-distribution detection metrics, and Holm-Bonferroni significance tests). Zero patient-level rows, prediction arrays (`*.npz`), or model checkpoints (`*.pkl`) are stored in this repository in compliance with the PhysioNet Data Use Agreement.

## Subdirectories

- `stage3a/` - MIMIC-IV vs. eICU 32-analyte ETL parity audit (`etl_parity_audit.csv`) and Fold 1 diagnostic checks.
- `stage3b/` - 5-fold MIMIC-IV clean, progressive MNAR (0-70%), and clinical panel-dropout summaries, zero-shot eICU transfer, 5-fold eICU internal CV (in-hospital and ICU mortality), runtime logs, and DeLong/bootstrap statistics.
- `stage3c/` - Full A0-A6 component ablation matrices, CQR vs. uncalibrated raw quantile masked-analyte coverage (`task2_cqr_vs_raw_picp.csv`), complete zero-shot eICU transfer including `MICE+XGBoost`, `A0`, and `A2 (-W)`, and eICU observed-panel / Renal+Hematology OOD audits.
- `input_gate_audit/` - Head-to-head comparison of `DW-U_route` against static input-space CQR gates (`Gate-A`, `Gate-B`, `Gate-C1`, `Gate-C2`, `Gate-C2-T`) bolted onto `MICE+XGBoost`, including clinical panel selectivity and baseline-risk confounder logit-space damage controls.
- `adaptive_fusion/` - Conformal routing-entropy-gated adaptive fusion (`Adapt-DW`), negative control on naive logit temperature scaling, exact matched-coverage (`10.64%`) zero-shot eICU table, and synthetic Theorem 1-2 verification results.
- `jbi_summary/` - Consolidated 5-fold `Adapt-DW[q70_q98]` tables, schedule sensitivity (`q70_q98`, `q80_q99`, `q85_q995`), Holm-Bonferroni significance suites, panel-loss dose-response (`0-3` dropped panels), and Brier Skill Score (`BSS`) retained-vs-deferred summaries.
