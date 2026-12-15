"""Configuration and harmonized clinical schema for JUCO v2 (Track B & Track A)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# Harmonized Vital Signs (7 analytes)
# ---------------------------------------------------------------------------
# Note: MIMIC-IV itemid 223761 is Fahrenheit and is converted to Celsius
# via (valuenum - 32.0) * 5.0 / 9.0 in SQL BEFORE bounds & aggregation.
# Note: eICU vitalAperiodic.csv.gz is absent in the local PhysioNet download;
# eICU vitalPeriodic BP reflects invasive arterial monitoring only.
HARMONIZED_VITALS: Dict[str, Dict] = {
    "heart_rate": {
        "mimic_itemids": [220045],
        "eicu_col": "heartrate",
        "bounds": (10.0, 300.0),
        "panel": "Vitals",
    },
    "sbp": {
        "mimic_itemids": [220050, 220179],
        "eicu_col": "systemicsystolic",
        "bounds": (20.0, 300.0),
        "panel": "Vitals",
    },
    "dbp": {
        "mimic_itemids": [220051, 220180],
        "eicu_col": "systemicdiastolic",
        "bounds": (10.0, 200.0),
        "panel": "Vitals",
    },
    "mbp": {
        "mimic_itemids": [220052, 220181],
        "eicu_col": "systemicmean",
        "bounds": (15.0, 250.0),
        "panel": "Vitals",
    },
    "resp_rate": {
        "mimic_itemids": [220210, 224690],
        "eicu_col": "respiration",
        "bounds": (2.0, 80.0),
        "panel": "Vitals",
    },
    "spo2": {
        "mimic_itemids": [220277],
        "eicu_col": "sao2",
        "bounds": (20.0, 100.0),
        "panel": "Vitals",
    },
    "temperature": {
        "mimic_itemids": [223761, 223762],
        "mimic_f_itemid": 223761,
        "eicu_col": "temperature",
        "bounds": (25.0, 45.0),
        "panel": "Vitals",
    },
}


# ---------------------------------------------------------------------------
# Harmonized Laboratory Analytes (25 analytes across 5 clinical panels)
# ---------------------------------------------------------------------------
HARMONIZED_LABS: Dict[str, Dict] = {
    # Panel 1: ABG / Perfusion (5)
    "lactate": {
        "mimic_itemids": [50813],
        "eicu_labnames": ["lactate"],
        "bounds": (0.1, 35.0),
        "panel": "ABG",
    },
    "ph": {
        "mimic_itemids": [50820],
        "eicu_labnames": ["pH"],
        "bounds": (6.5, 7.8),
        "panel": "ABG",
    },
    "pao2": {
        "mimic_itemids": [50821],
        "eicu_labnames": ["paO2"],
        "bounds": (15.0, 700.0),
        "panel": "ABG",
    },
    "paco2": {
        "mimic_itemids": [50818],
        "eicu_labnames": ["paCO2"],
        "bounds": (5.0, 180.0),
        "panel": "ABG",
    },
    "base_excess": {
        "mimic_itemids": [50802],
        "eicu_labnames": ["Base Excess"],
        "bounds": (-40.0, 40.0),
        "panel": "ABG",
    },
    # Panel 2: Liver / Nutritional (5)
    "bilirubin": {
        "mimic_itemids": [50885],
        "eicu_labnames": ["total bilirubin"],
        "bounds": (0.05, 80.0),
        "panel": "Liver",
    },
    "albumin": {
        "mimic_itemids": [50862],
        "eicu_labnames": ["albumin"],
        "bounds": (0.5, 7.0),
        "panel": "Liver",
    },
    "ast": {
        "mimic_itemids": [50878],
        "eicu_labnames": ["AST (SGOT)"],
        "bounds": (1.0, 15000.0),
        "panel": "Liver",
    },
    "alt": {
        "mimic_itemids": [50861],
        "eicu_labnames": ["ALT (SGPT)"],
        "bounds": (1.0, 15000.0),
        "panel": "Liver",
    },
    "alp": {
        "mimic_itemids": [50863],
        "eicu_labnames": ["alkaline phos."],
        "bounds": (1.0, 15000.0),
        "panel": "Liver",
    },
    # Panel 3: Coagulation (3)
    "inr": {
        "mimic_itemids": [51237],
        "eicu_labnames": ["PT - INR"],
        "bounds": (0.5, 25.0),
        "panel": "Coagulation",
    },
    "pt": {
        "mimic_itemids": [51274],
        "eicu_labnames": ["PT"],
        "bounds": (5.0, 200.0),
        "panel": "Coagulation",
    },
    "ptt": {
        "mimic_itemids": [51275],
        "eicu_labnames": ["PTT"],
        "bounds": (10.0, 250.0),
        "panel": "Coagulation",
    },
    # Panel 4: Renal / Electrolytes / Metabolic (8)
    "creatinine": {
        "mimic_itemids": [50912],
        "eicu_labnames": ["creatinine"],
        "bounds": (0.1, 30.0),
        "panel": "Renal_Metabolic",
    },
    "bun": {
        "mimic_itemids": [51006],
        "eicu_labnames": ["BUN"],
        "bounds": (1.0, 250.0),
        "panel": "Renal_Metabolic",
    },
    "potassium": {
        "mimic_itemids": [50971],
        "eicu_labnames": ["potassium"],
        "bounds": (1.0, 12.0),
        "panel": "Renal_Metabolic",
    },
    "sodium": {
        "mimic_itemids": [50983],
        "eicu_labnames": ["sodium"],
        "bounds": (100.0, 190.0),
        "panel": "Renal_Metabolic",
    },
    "chloride": {
        "mimic_itemids": [50902],
        "eicu_labnames": ["chloride"],
        "bounds": (60.0, 160.0),
        "panel": "Renal_Metabolic",
    },
    "bicarbonate": {
        "mimic_itemids": [50882],
        "eicu_labnames": ["bicarbonate"],
        "bounds": (2.0, 60.0),
        "panel": "Renal_Metabolic",
    },
    "anion_gap": {
        "mimic_itemids": [50868],
        "eicu_labnames": ["anion gap"],
        "bounds": (0.0, 60.0),
        "panel": "Renal_Metabolic",
    },
    "glucose": {
        "mimic_itemids": [50931, 50809],
        "eicu_labnames": ["glucose"],
        "bounds": (10.0, 1500.0),
        "panel": "Renal_Metabolic",
    },
    # Panel 5: Hematology (4)
    "wbc": {
        "mimic_itemids": [51301],
        "eicu_labnames": ["WBC x 1000"],
        "bounds": (0.1, 300.0),
        "panel": "Hematology",
    },
    "hemoglobin": {
        "mimic_itemids": [51222],
        "eicu_labnames": ["Hgb"],
        "bounds": (2.0, 25.0),
        "panel": "Hematology",
    },
    "platelets": {
        "mimic_itemids": [51265],
        "eicu_labnames": ["platelets x 1000"],
        "bounds": (1.0, 2000.0),
        "panel": "Hematology",
    },
    "rdw": {
        "mimic_itemids": [51277],
        "eicu_labnames": ["RDW"],
        "bounds": (8.0, 40.0),
        "panel": "Hematology",
    },
}

CLINICAL_PANELS: Dict[str, List[str]] = {
    "Vitals": list(HARMONIZED_VITALS.keys()),
    "ABG": [k for k, v in HARMONIZED_LABS.items() if v["panel"] == "ABG"],
    "Liver": [k for k, v in HARMONIZED_LABS.items() if v["panel"] == "Liver"],
    "Coagulation": [k for k, v in HARMONIZED_LABS.items() if v["panel"] == "Coagulation"],
    "Renal_Metabolic": [k for k, v in HARMONIZED_LABS.items() if v["panel"] == "Renal_Metabolic"],
    "Hematology": [k for k, v in HARMONIZED_LABS.items() if v["panel"] == "Hematology"],
}

VITAL_STATS: Tuple[str, ...] = ("min", "max", "mean", "last", "delta", "std", "ols_slope")
LAB_STATS: Tuple[str, ...] = ("min", "max", "last", "delta", "count")
VITAL_IMPUTE_STATS: Tuple[str, ...] = ("last",)
LAB_IMPUTE_STATS: Tuple[str, ...] = ("max", "last")
ASYMMETRIC_MIN_ANALYTES: Tuple[str, ...] = (
    "sbp", "mbp", "spo2", "temperature", "ph", "pao2", "hemoglobin", "platelets"
)
CROSS_RATIO_DEFS: Dict[str, Tuple[str, str]] = {
    "shock_index": ("heart_rate", "sbp"),
    "pulse_pressure": ("sbp", "dbp"),
    "bun_cr_ratio": ("bun", "creatinine"),
    "ast_alt_ratio": ("ast", "alt"),
    "spo2_rr_ratio": ("spo2", "resp_rate"),
}


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@dataclass
class JUCOv2Config:
    """Central configuration for JUCO v2."""

    # Paths (override via JUCO_DATA_ROOT env var or constructor arguments)
    data_root: str = field(default_factory=lambda: os.environ.get("JUCO_DATA_ROOT", REPO_ROOT))
    mimic_dir: str = ""
    eicu_dir: str = ""
    cache_dir: str = field(default_factory=lambda: os.path.join(REPO_ROOT, "cache"))
    output_dir: str = field(default_factory=lambda: os.path.join(REPO_ROOT, "results", "stage3a"))

    # Cohort / Window
    observation_window_h: int = 24
    min_los_h: float = 24.0
    max_los_days: float = 30.0
    min_age: int = 18

    # Cross-validation & 4-way split (D_tr, D_val, D_cal1, D_cal2)
    n_folds: int = 5
    inner_ratios: Tuple[float, float, float, float] = (0.60, 0.15, 0.15, 0.10)
    seed: int = 42
    min_indicator_miss_rate: float = 0.005

    # Phase 1: Unbiased CQR Quantile Imputer
    cqr_alpha_low: float = 0.05
    cqr_alpha_high: float = 0.95
    cqr_target_coverage: float = 0.90
    lgbm_n_estimators: int = 150
    lgbm_learning_rate: float = 0.08
    lgbm_max_depth: int = 4
    lgbm_num_leaves: int = 15
    lgbm_max_bin: int = 63
    lgbm_min_child_samples: int = 40
    lgbm_colsample_bytree: float = 0.50
    lgbm_subsample: float = 0.80
    lgbm_early_stopping: int = 15

    # Phase 2: Asymmetric Trapezoid
    eta_default: float = 0.20

    # Phase 3: Parallel Fuzzy Decision Forest
    gamma_default: float = 3.5
    n_trees: int = 300
    max_depth: int = 16
    min_leaf_samples: int = 15
    subsample_ratio: float = 0.85
    mtry_mode: str = "ratio"  # "sqrt_or_quarter" or "ratio"
    mtry_ratio: float = 0.25
    n_quantiles: int = 24
    n_extra_cuts: int = 8
    split_mode: str = "quantile"        # "quantile" or "extra"
    criterion: str = "ig"               # "ig", "hellinger", or "gini"
    laplace_alpha: float = 2.0
    active_weight_eps: float = 1e-3

    # Nested 2D DE (eta, gamma)
    de_proxy_trees: int = 24
    de_proxy_samples: int = 8000
    de_proxy_depth: int = 10
    de_proxy_mtry_ratio: float = 0.20
    de_maxiter: int = 5
    de_popsize: int = 4
    de_patience: int = 2

    # Phase 4: Calibration & Abstention
    calibrator_type: str = "platt"      # "platt", "isotonic", or "beta"
    abstain_mcar_rate: float = 0.25

    # Hardware
    n_jobs: int = field(default_factory=lambda: max(1, os.cpu_count() or 4))

    def __post_init__(self) -> None:
        if not self.mimic_dir:
            self.mimic_dir = os.path.join(self.data_root, "mimic-iv")
        if not self.eicu_dir:
            self.eicu_dir = os.path.join(self.data_root, "eicu")
        os.makedirs(self.cache_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)
