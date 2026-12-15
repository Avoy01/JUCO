"""ETL loaders for Track B (clean TRIPOD+AI MIMIC-IV & eICU) and Track A (legacy bridge),
plus mandatory MIMIC-IV <-> eICU unit/distribution parity verification.
"""

from __future__ import annotations

import gc
import os
import sys
from typing import Dict, List, Tuple

import duckdb
import numpy as np
import pandas as pd

from .config import (
    HARMONIZED_LABS,
    HARMONIZED_VITALS,
    JUCOv2Config,
    LAB_STATS,
    VITAL_STATS,
)


def _resolve_existing(base: str, *parts: str) -> str:
    """Prefer uncompressed .csv if present alongside .csv.gz for faster DuckDB scans, else .csv.gz."""
    rel = os.path.join(base, *parts)
    if rel.endswith(".csv.gz"):
        uncompressed = rel[:-3]
        if os.path.exists(uncompressed):
            return uncompressed
    if os.path.exists(rel):
        return rel
    if not rel.endswith(".gz") and os.path.exists(rel + ".gz"):
        return rel + ".gz"
    raise FileNotFoundError(f"Missing required data file: {rel}")


def get_trackB_feature_columns() -> List[str]:
    """Deterministic harmonized feature column order shared across MIMIC-IV and eICU."""
    cols: List[str] = ["age", "gender"]
    for v in HARMONIZED_VITALS:
        for st in VITAL_STATS:
            cols.append(f"{v}_{st}")
    for lab in HARMONIZED_LABS:
        for st in LAB_STATS:
            cols.append(f"{lab}_{st}")
    return cols


def load_mimic_trackB(cfg: JUCOv2Config, force_rebuild: bool = False) -> pd.DataFrame:
    """Load clean TRIPOD+AI MIMIC-IV Track B cohort (age>=18, 24h<=LOS<=30d, alive@24h, no hadm_id dedup bug)."""
    cache_path = os.path.join(cfg.cache_dir, "mimic_trackB.parquet")
    if os.path.exists(cache_path) and not force_rebuild:
        df = pd.read_parquet(cache_path)
        print(f"[ETL] Loaded cached MIMIC-IV Track B: {len(df):,} stays, {df['subject_id'].nunique():,} patients, mort={df['mortality'].mean():.4f}")
        return df

    base = cfg.mimic_dir
    patients = pd.read_csv(
        _resolve_existing(base, "hosp", "patients.csv.gz"),
        usecols=["subject_id", "gender", "anchor_age"],
    )
    admissions = pd.read_csv(
        _resolve_existing(base, "hosp", "admissions.csv.gz"),
        usecols=["subject_id", "hadm_id", "hospital_expire_flag", "deathtime"],
        parse_dates=["deathtime"],
    )
    icustays = pd.read_csv(
        _resolve_existing(base, "icu", "icustays.csv.gz"),
        usecols=["subject_id", "hadm_id", "stay_id", "intime", "los"],
        parse_dates=["intime"],
    )

    stays = icustays.merge(admissions, on=["subject_id", "hadm_id"], how="inner")
    stays = stays.merge(patients, on="subject_id", how="inner")

    # Track B strict cohort inclusion (no in-window deaths / immortal time leakage)
    alive_24h = stays["deathtime"].isna() | (
        (stays["deathtime"] - stays["intime"]).dt.total_seconds() > cfg.observation_window_h * 3600
    )
    stays = stays[
        (stays["anchor_age"] >= cfg.min_age)
        & (stays["los"] >= cfg.min_los_h / 24.0)
        & (stays["los"] <= cfg.max_los_days)
        & alive_24h
    ].copy()
    stays = stays.reset_index(drop=True)

    con = duckdb.connect()
    con.execute("SET threads TO 8")
    con.register("stays_df", stays[["stay_id", "hadm_id", "intime"]])

    # ---- Vitals (chartevents) ----
    chart_path = _resolve_existing(base, "icu", "chartevents.csv.gz").replace("\\", "/")
    all_vital_ids = [i for spec in HARMONIZED_VITALS.values() for i in spec["mimic_itemids"]]
    vital_id_csv = ",".join(map(str, all_vital_ids))

    vital_case_parts = []
    vital_bounds_parts = []
    for feat, spec in HARMONIZED_VITALS.items():
        id_csv = ",".join(map(str, spec["mimic_itemids"]))
        vital_case_parts.append(f"WHEN c.itemid IN ({id_csv}) THEN '{feat}'")
        lo, hi = spec["bounds"]
        vital_bounds_parts.append(f"(feat = '{feat}' AND val BETWEEN {lo} AND {hi})")

    vital_case_expr = "CASE " + " ".join(vital_case_parts) + " END"
    vital_bounds_expr = " OR ".join(vital_bounds_parts)

    print("[ETL] Streaming MIMIC-IV chartevents (with F->C temp conversion & bounds)...")
    vitals_sql = f"""
    WITH raw_v AS (
        SELECT
            c.stay_id,
            {vital_case_expr} AS feat,
            CASE WHEN c.itemid = 223761 THEN (c.valuenum - 32.0) * 5.0 / 9.0 ELSE c.valuenum END AS val,
            EPOCH(c.charttime::TIMESTAMP - s.intime::TIMESTAMP) AS dt_sec
        FROM read_csv_auto('{chart_path}', header=true, delim=',', quote='"', ignore_errors=true, null_padding=true) c
        JOIN stays_df s ON c.stay_id = s.stay_id
        WHERE c.itemid IN ({vital_id_csv})
          AND c.valuenum IS NOT NULL
    )
    SELECT
        stay_id,
        feat,
        MIN(val) AS vmin,
        MAX(val) AS vmax,
        AVG(val) AS vmean,
        STDDEV_SAMP(val) AS vstd,
        ARG_MIN(val, dt_sec) AS vfirst,
        ARG_MAX(val, dt_sec) AS vlast,
        REGR_SLOPE(val, dt_sec / 3600.0) AS vslope,
        COUNT(val) AS vcount
    FROM raw_v
    WHERE dt_sec >= 0 AND dt_sec <= {cfg.observation_window_h * 3600}
      AND ({vital_bounds_expr})
    GROUP BY stay_id, feat
    """
    vitals_long = con.execute(vitals_sql).fetchdf()

    vitals_wide = pd.DataFrame({"stay_id": stays["stay_id"].values}).set_index("stay_id")
    for feat in HARMONIZED_VITALS:
        sub = vitals_long[vitals_long["feat"] == feat].set_index("stay_id")
        s_min = sub["vmin"].reindex(vitals_wide.index)
        s_max = sub["vmax"].reindex(vitals_wide.index)
        s_mean = sub["vmean"].reindex(vitals_wide.index)
        s_last = sub["vlast"].reindex(vitals_wide.index)
        s_first = sub["vfirst"].reindex(vitals_wide.index)
        s_std = sub["vstd"].reindex(vitals_wide.index)
        s_slope = sub["vslope"].reindex(vitals_wide.index)
        s_cnt = sub["vcount"].reindex(vitals_wide.index).fillna(0)

        s_delta = s_last - s_first
        single = s_cnt == 1
        s_delta = s_delta.where(~single, 0.0)
        s_std = s_std.where(~single, 0.0)
        # If multiple measurements had identical timestamp (var_t=0), REGR_SLOPE is NaN; set to 0.0 when cnt>=1 and measured
        s_slope = s_slope.where(~(s_cnt >= 1) | s_slope.notna(), 0.0)
        s_slope = s_slope.where(s_cnt >= 1, np.nan)

        vitals_wide[f"{feat}_min"] = s_min.astype(np.float32)
        vitals_wide[f"{feat}_max"] = s_max.astype(np.float32)
        vitals_wide[f"{feat}_mean"] = s_mean.astype(np.float32)
        vitals_wide[f"{feat}_last"] = s_last.astype(np.float32)
        vitals_wide[f"{feat}_delta"] = s_delta.astype(np.float32)
        vitals_wide[f"{feat}_std"] = s_std.astype(np.float32)
        vitals_wide[f"{feat}_ols_slope"] = s_slope.astype(np.float32)
    del vitals_long
    gc.collect()

    # ---- Labs (labevents, stay-level join WITHOUT hadm_id dedup bug!) ----
    lab_path = _resolve_existing(base, "hosp", "labevents.csv.gz").replace("\\", "/")
    all_lab_ids = [i for spec in HARMONIZED_LABS.values() for i in spec["mimic_itemids"]]
    lab_id_csv = ",".join(map(str, all_lab_ids))

    lab_case_parts = []
    lab_bounds_parts = []
    for feat, spec in HARMONIZED_LABS.items():
        id_csv = ",".join(map(str, spec["mimic_itemids"]))
        lab_case_parts.append(f"WHEN l.itemid IN ({id_csv}) THEN '{feat}'")
        lo, hi = spec["bounds"]
        lab_bounds_parts.append(f"(feat = '{feat}' AND val BETWEEN {lo} AND {hi})")

    lab_case_expr = "CASE " + " ".join(lab_case_parts) + " END"
    lab_bounds_expr = " OR ".join(lab_bounds_parts)

    print("[ETL] Streaming MIMIC-IV labevents (stay-level join, all 25 harmonized labs)...")
    labs_sql = f"""
    WITH raw_l AS (
        SELECT
            s.stay_id,
            {lab_case_expr} AS feat,
            l.valuenum AS val,
            EPOCH(l.charttime::TIMESTAMP - s.intime::TIMESTAMP) AS dt_sec
        FROM read_csv_auto('{lab_path}', header=true, delim=',', quote='"', ignore_errors=true, null_padding=true) l
        JOIN stays_df s ON l.hadm_id = s.hadm_id
        WHERE l.itemid IN ({lab_id_csv})
          AND l.valuenum IS NOT NULL
    )
    SELECT
        stay_id,
        feat,
        MIN(val) AS vmin,
        MAX(val) AS vmax,
        ARG_MIN(val, dt_sec) AS vfirst,
        ARG_MAX(val, dt_sec) AS vlast,
        COUNT(val) AS vcount
    FROM raw_l
    WHERE dt_sec >= 0 AND dt_sec <= {cfg.observation_window_h * 3600}
      AND ({lab_bounds_expr})
    GROUP BY stay_id, feat
    """
    labs_long = con.execute(labs_sql).fetchdf()
    con.close()

    labs_wide = pd.DataFrame({"stay_id": stays["stay_id"].values}).set_index("stay_id")
    for feat in HARMONIZED_LABS:
        sub = labs_long[labs_long["feat"] == feat].set_index("stay_id")
        s_min = sub["vmin"].reindex(labs_wide.index)
        s_max = sub["vmax"].reindex(labs_wide.index)
        s_last = sub["vlast"].reindex(labs_wide.index)
        s_first = sub["vfirst"].reindex(labs_wide.index)
        s_cnt = sub["vcount"].reindex(labs_wide.index).fillna(0)
        s_delta = (s_last - s_first).where(s_cnt != 1, 0.0)

        labs_wide[f"{feat}_min"] = s_min.astype(np.float32)
        labs_wide[f"{feat}_max"] = s_max.astype(np.float32)
        labs_wide[f"{feat}_last"] = s_last.astype(np.float32)
        labs_wide[f"{feat}_delta"] = s_delta.astype(np.float32)
        labs_wide[f"{feat}_count"] = s_cnt.astype(np.float32)
    del labs_long
    gc.collect()

    out = pd.DataFrame({
        "subject_id": stays["subject_id"].values,
        "stay_id": stays["stay_id"].values,
        "mortality": stays["hospital_expire_flag"].astype(np.int32).values,
        "age": stays["anchor_age"].astype(np.float32).values,
        "gender": (stays["gender"] == "M").astype(np.float32).values,
    }).set_index("stay_id")
    out = out.join(vitals_wide, how="left").join(labs_wide, how="left").reset_index()

    ordered_cols = ["subject_id", "stay_id", "mortality"] + get_trackB_feature_columns()
    out = out[ordered_cols]
    out.to_parquet(cache_path, index=False)
    print(f"[ETL] Saved MIMIC-IV Track B: {len(out):,} stays, {out['subject_id'].nunique():,} patients, mort={out['mortality'].mean():.4f}")
    return out


def load_eicu_trackB(cfg: JUCOv2Config, force_rebuild: bool = False) -> pd.DataFrame:
    """Load clean TRIPOD+AI eICU Track B cohort harmonized with MIMIC-IV."""
    cache_path = os.path.join(cfg.cache_dir, "eicu_trackB.parquet")
    if os.path.exists(cache_path) and not force_rebuild:
        df = pd.read_parquet(cache_path)
        print(f"[ETL] Loaded cached eICU Track B: {len(df):,} stays, {df['subject_id'].nunique():,} patients, hosp_mort={df['mortality'].mean():.4f}")
        return df

    base = cfg.eicu_dir
    window_min = cfg.observation_window_h * 60
    pat = pd.read_csv(
        _resolve_existing(base, "patient.csv.gz"),
        usecols=[
            "patientunitstayid", "uniquepid", "age", "gender",
            "unitdischargestatus", "hospitaldischargestatus",
            "unitdischargeoffset", "hospitaldischargeoffset", "hospitalid",
        ],
        low_memory=False,
    )
    pat["age_num"] = pd.to_numeric(pat["age"].replace("> 89", "90"), errors="coerce")
    pat = pat[
        (pat["age_num"] >= cfg.min_age)
        & (pat["unitdischargeoffset"] >= window_min)
        & (pat["unitdischargeoffset"] <= cfg.max_los_days * 1440)
        & (pat["hospitaldischargestatus"].isin(["Alive", "Expired"]))
    ].copy()
    pat = pat[~((pat["hospitaldischargestatus"] == "Expired") & (pat["hospitaldischargeoffset"] <= window_min))].copy()
    pat["mortality"] = (pat["hospitaldischargestatus"] == "Expired").astype(np.int32)
    pat["icu_mortality"] = (pat["unitdischargestatus"] == "Expired").astype(np.int32)
    pat["gender_bin"] = (pat["gender"].astype(str).str.upper() == "MALE").astype(np.float32)
    pat = pat.rename(columns={"uniquepid": "subject_id", "patientunitstayid": "stay_id"}).reset_index(drop=True)

    con = duckdb.connect()
    con.execute("SET threads TO 8")
    con.register("stays_df", pat[["stay_id"]])

    # ---- Vitals (vitalPeriodic) ----
    vp_path = _resolve_existing(base, "vitalPeriodic.csv.gz").replace("\\", "/")
    vp_exprs = []
    for feat, spec in HARMONIZED_VITALS.items():
        col = spec["eicu_col"]
        lo, hi = spec["bounds"]
        clean_col = f"CASE WHEN vp.{col} BETWEEN {lo} AND {hi} THEN vp.{col} ELSE NULL END"
        vp_exprs.append(f"""
            MIN({clean_col}) AS {feat}_min,
            MAX({clean_col}) AS {feat}_max,
            AVG({clean_col}) AS {feat}_mean,
            STDDEV_SAMP({clean_col}) AS {feat}_std,
            ARG_MIN({clean_col}, vp.observationoffset) AS {feat}_first,
            ARG_MAX({clean_col}, vp.observationoffset) AS {feat}_last,
            REGR_SLOPE({clean_col}, vp.observationoffset / 60.0) AS {feat}_ols_slope,
            COUNT({clean_col}) AS {feat}_count
        """)

    print("[ETL] Streaming eICU vitalPeriodic (with bounds)...")
    vp_sql = f"""
    SELECT vp.patientunitstayid AS stay_id, {", ".join(vp_exprs)}
    FROM read_csv_auto('{vp_path}', header=true, ignore_errors=true) vp
    JOIN stays_df s ON vp.patientunitstayid = s.stay_id
    WHERE vp.observationoffset >= 0 AND vp.observationoffset <= {window_min}
    GROUP BY vp.patientunitstayid
    """
    vp_df = con.execute(vp_sql).fetchdf().set_index("stay_id")

    vitals_wide = pd.DataFrame({"stay_id": pat["stay_id"].values}).set_index("stay_id")
    for feat in HARMONIZED_VITALS:
        s_min = vp_df[f"{feat}_min"].reindex(vitals_wide.index)
        s_max = vp_df[f"{feat}_max"].reindex(vitals_wide.index)
        s_mean = vp_df[f"{feat}_mean"].reindex(vitals_wide.index)
        s_last = vp_df[f"{feat}_last"].reindex(vitals_wide.index)
        s_first = vp_df[f"{feat}_first"].reindex(vitals_wide.index)
        s_std = vp_df[f"{feat}_std"].reindex(vitals_wide.index)
        s_slope = vp_df[f"{feat}_ols_slope"].reindex(vitals_wide.index)
        s_cnt = vp_df[f"{feat}_count"].reindex(vitals_wide.index).fillna(0)

        s_delta = (s_last - s_first).where(s_cnt != 1, 0.0)
        s_std = s_std.where(s_cnt != 1, 0.0)
        s_slope = s_slope.where(~(s_cnt >= 1) | s_slope.notna(), 0.0)
        s_slope = s_slope.where(s_cnt >= 1, np.nan)

        vitals_wide[f"{feat}_min"] = s_min.astype(np.float32)
        vitals_wide[f"{feat}_max"] = s_max.astype(np.float32)
        vitals_wide[f"{feat}_mean"] = s_mean.astype(np.float32)
        vitals_wide[f"{feat}_last"] = s_last.astype(np.float32)
        vitals_wide[f"{feat}_delta"] = s_delta.astype(np.float32)
        vitals_wide[f"{feat}_std"] = s_std.astype(np.float32)
        vitals_wide[f"{feat}_ols_slope"] = s_slope.astype(np.float32)
    del vp_df
    gc.collect()

    # ---- Labs (lab.csv.gz) ----
    lab_path = _resolve_existing(base, "lab.csv.gz").replace("\\", "/")
    lab_case_parts = []
    lab_bounds_parts = []
    all_names = []
    for feat, spec in HARMONIZED_LABS.items():
        for nm in spec["eicu_labnames"]:
            lab_case_parts.append(f"WHEN l.labname = '{nm}' THEN '{feat}'")
            all_names.append(f"'{nm}'")
        lo, hi = spec["bounds"]
        lab_bounds_parts.append(f"(feat = '{feat}' AND val BETWEEN {lo} AND {hi})")

    lab_case_expr = "CASE " + " ".join(lab_case_parts) + " END"
    lab_bounds_expr = " OR ".join(lab_bounds_parts)
    name_filter = ", ".join(all_names)

    print("[ETL] Streaming eICU lab.csv.gz (all 25 harmonized labs with bounds)...")
    labs_sql = f"""
    WITH raw_l AS (
        SELECT
            l.patientunitstayid AS stay_id,
            {lab_case_expr} AS feat,
            TRY_CAST(l.labresult AS DOUBLE) AS val,
            l.labresultoffset AS dt_min
        FROM read_csv_auto('{lab_path}', header=true, ignore_errors=true) l
        JOIN stays_df s ON l.patientunitstayid = s.stay_id
        WHERE l.labname IN ({name_filter})
          AND l.labresultoffset >= 0
          AND l.labresultoffset <= {window_min}
    )
    SELECT
        stay_id,
        feat,
        MIN(val) AS vmin,
        MAX(val) AS vmax,
        ARG_MIN(val, dt_min) AS vfirst,
        ARG_MAX(val, dt_min) AS vlast,
        COUNT(val) AS vcount
    FROM raw_l
    WHERE val IS NOT NULL AND feat IS NOT NULL AND ({lab_bounds_expr})
    GROUP BY stay_id, feat
    """
    labs_long = con.execute(labs_sql).fetchdf()
    con.close()

    labs_wide = pd.DataFrame({"stay_id": pat["stay_id"].values}).set_index("stay_id")
    for feat in HARMONIZED_LABS:
        sub = labs_long[labs_long["feat"] == feat].set_index("stay_id")
        s_min = sub["vmin"].reindex(labs_wide.index)
        s_max = sub["vmax"].reindex(labs_wide.index)
        s_last = sub["vlast"].reindex(labs_wide.index)
        s_first = sub["vfirst"].reindex(labs_wide.index)
        s_cnt = sub["vcount"].reindex(labs_wide.index).fillna(0)
        s_delta = (s_last - s_first).where(s_cnt != 1, 0.0)

        labs_wide[f"{feat}_min"] = s_min.astype(np.float32)
        labs_wide[f"{feat}_max"] = s_max.astype(np.float32)
        labs_wide[f"{feat}_last"] = s_last.astype(np.float32)
        labs_wide[f"{feat}_delta"] = s_delta.astype(np.float32)
        labs_wide[f"{feat}_count"] = s_cnt.astype(np.float32)
    del labs_long
    gc.collect()

    out = pd.DataFrame({
        "subject_id": pat["subject_id"].values,
        "stay_id": pat["stay_id"].values,
        "mortality": pat["mortality"].values,
        "icu_mortality": pat["icu_mortality"].values,
        "hospitalid": pat["hospitalid"].values,
        "age": pat["age_num"].astype(np.float32).values,
        "gender": pat["gender_bin"].values,
    }).set_index("stay_id")
    out = out.join(vitals_wide, how="left").join(labs_wide, how="left").reset_index()

    ordered_cols = ["subject_id", "stay_id", "mortality", "icu_mortality", "hospitalid"] + get_trackB_feature_columns()
    out = out[ordered_cols]
    out.to_parquet(cache_path, index=False)
    print(f"[ETL] Saved eICU Track B: {len(out):,} stays, {out['subject_id'].nunique():,} patients, hosp_mort={out['mortality'].mean():.4f}")
    return out


def run_etl_parity_audit(df_mimic: pd.DataFrame, df_eicu: pd.DataFrame, out_csv: str) -> pd.DataFrame:
    """Verify cross-hospital unit, median, IQR, and missingness parity across all 32 analytes."""
    rows = []
    all_analytes = list(HARMONIZED_VITALS.keys()) + list(HARMONIZED_LABS.keys())
    for analyte in all_analytes:
        col = f"{analyte}_last"
        m_vals = df_mimic[col].dropna()
        e_vals = df_eicu[col].dropna()
        m_med = float(m_vals.median()) if len(m_vals) else np.nan
        m_q25, m_q75 = (float(m_vals.quantile(0.25)), float(m_vals.quantile(0.75))) if len(m_vals) else (np.nan, np.nan)
        e_med = float(e_vals.median()) if len(e_vals) else np.nan
        e_q25, e_q75 = (float(e_vals.quantile(0.25)), float(e_vals.quantile(0.75))) if len(e_vals) else (np.nan, np.nan)
        m_miss = float(df_mimic[col].isna().mean() * 100.0)
        e_miss = float(df_eicu[col].isna().mean() * 100.0)

        if abs(m_med) > 1.0:
            rel_diff = abs(e_med - m_med) / abs(m_med)
        else:
            iqr_pool = max(m_q75 - m_q25, e_q75 - e_q25, 1.0)
            rel_diff = abs(e_med - m_med) / iqr_pool

        cnt_col = f"{analyte}_count"
        m_cnt_med = float(df_mimic[cnt_col].median()) if cnt_col in df_mimic.columns else np.nan
        e_cnt_med = float(df_eicu[cnt_col].median()) if cnt_col in df_eicu.columns else np.nan

        flags = []
        if rel_diff > 0.25:
            flags.append(f"MED_SHIFT({rel_diff:.2f})")
        if analyte in ("sbp", "dbp", "mbp") and e_miss > 70.0:
            flags.append("EICU_INVASIVE_BP_ONLY")
        rows.append({
            "Analyte": analyte,
            "Panel": HARMONIZED_VITALS.get(analyte, HARMONIZED_LABS.get(analyte))["panel"],
            "MIMIC_Median": round(m_med, 3),
            "MIMIC_IQR": f"[{m_q25:.2f}, {m_q75:.2f}]",
            "MIMIC_Miss%": round(m_miss, 1),
            "eICU_Median": round(e_med, 3),
            "eICU_IQR": f"[{e_q25:.2f}, {e_q75:.2f}]",
            "eICU_Miss%": round(e_miss, 1),
            "RelDiff": round(rel_diff, 3),
            "MIMIC_CntMed": m_cnt_med,
            "eICU_CntMed": e_cnt_med,
            "Notes": ";".join(flags) if flags else "OK",
        })

    audit_df = pd.DataFrame(rows)
    audit_df.to_csv(out_csv, index=False)
    return audit_df


def load_mimic_legacy_trackA(cfg: JUCOv2Config, force_rebuild: bool = False) -> pd.DataFrame:
    """Load exact legacy 82,785-stay MIMIC-IV cohort using identical legacy SQL
    (keeping hadm_id dedup and raw F+C temperature), reading uncompressed labevents.csv when present.
    """
    cache_path = os.path.join(cfg.cache_dir, "mimic_legacy_trackA.parquet")
    if os.path.exists(cache_path) and not force_rebuild:
        df = pd.read_parquet(cache_path)
        print(f"[ETL] Loaded cached Legacy Track A: {len(df):,} stays, mort={df['mortality'].mean():.4f}")
        return df

    base = cfg.mimic_dir
    con = duckdb.connect()
    con.execute("SET threads TO 8")

    patients = pd.read_csv(
        _resolve_existing(base, "hosp", "patients.csv.gz"),
        usecols=["subject_id", "gender", "anchor_age"],
    )
    admissions = pd.read_csv(
        _resolve_existing(base, "hosp", "admissions.csv.gz"),
        usecols=["subject_id", "hadm_id", "hospital_expire_flag"],
        dtype={"hospital_expire_flag": int},
    )
    icustays = pd.read_csv(
        _resolve_existing(base, "icu", "icustays.csv.gz"),
        usecols=["subject_id", "hadm_id", "stay_id", "intime"],
        parse_dates=["intime"],
    )
    stays = icustays.merge(admissions, on=["subject_id", "hadm_id"], how="inner")
    stays = stays.merge(patients, on="subject_id", how="inner")
    con.register("stays_df", stays[["stay_id", "hadm_id", "intime"]])

    leg_vitals = {
        "heart_rate": [220045], "sbp": [220050, 220179], "dbp": [220051, 220180],
        "mbp": [220052, 220181], "resp_rate": [220210, 224690], "spo2": [220277],
        "temperature": [223761, 223762],
    }
    leg_labs = {
        "lactate": [50813], "creatinine": [50912], "bun": [51006], "potassium": [50971],
        "sodium": [50983], "glucose": [50931, 50809], "wbc": [51301], "hemoglobin": [51222],
        "platelets": [51265], "bilirubin": [50885],
    }

    chart_path = _resolve_existing(base, "icu", "chartevents.csv.gz").replace("\\", "/")
    all_v = ",".join(str(i) for ids in leg_vitals.values() for i in ids)
    v_case = "CASE " + " ".join(f"WHEN itemid IN ({','.join(map(str, ids))}) THEN '{f}'" for f, ids in leg_vitals.items()) + " END"
    vitals_long = con.execute(f"""
        SELECT stay_id, feat,
               MIN(valuenum) AS vmin, MAX(valuenum) AS vmax,
               AVG(valuenum) AS vmean, STDDEV_SAMP(valuenum) AS vstd,
               ARG_MIN(valuenum, dt_sec) AS vfirst, ARG_MAX(valuenum, dt_sec) AS vlast,
               COUNT(valuenum) AS vcount
        FROM (
            SELECT c.stay_id, c.valuenum, {v_case} AS feat,
                   EPOCH(c.charttime::TIMESTAMP - s.intime::TIMESTAMP) AS dt_sec
            FROM read_csv_auto('{chart_path}', header=true, delim=',', quote='"', ignore_errors=true, null_padding=true) c
            JOIN stays_df s ON c.stay_id = s.stay_id
            WHERE c.itemid IN ({all_v}) AND c.valuenum IS NOT NULL
        ) sub
        WHERE dt_sec >= 0 AND dt_sec <= {cfg.observation_window_h * 3600}
        GROUP BY stay_id, feat
    """).fetchdf()

    vitals_cols = {}
    v_idx = pd.Index(vitals_long["stay_id"].unique(), name="stay_id")
    for feat in leg_vitals:
        sub = vitals_long[vitals_long["feat"] == feat].set_index("stay_id")
        if len(sub) > 0:
            vitals_cols[f"{feat}_min"] = sub["vmin"].reindex(v_idx)
            vitals_cols[f"{feat}_max"] = sub["vmax"].reindex(v_idx)
            vitals_cols[f"{feat}_mean"] = sub["vmean"].reindex(v_idx)
            vitals_cols[f"{feat}_std"] = sub["vstd"].reindex(v_idx)
            vitals_cols[f"{feat}_first"] = sub["vfirst"].reindex(v_idx)
            vitals_cols[f"{feat}_last"] = sub["vlast"].reindex(v_idx)
            vitals_cols[f"{feat}_delta"] = (sub["vlast"] - sub["vfirst"]).reindex(v_idx)
            vitals_cols[f"{feat}_slope"] = ((sub["vlast"] - sub["vfirst"]) / cfg.observation_window_h).reindex(v_idx)
            vitals_cols[f"{feat}_count"] = sub["vcount"].reindex(v_idx)
    vitals_agg = pd.DataFrame(vitals_cols, index=v_idx)
    del vitals_long
    gc.collect()

    hadm_map = stays[["hadm_id", "stay_id", "intime"]].drop_duplicates("hadm_id")
    con.register("hadm_df", hadm_map)
    lab_path = _resolve_existing(base, "hosp", "labevents.csv.gz").replace("\\", "/")
    all_l = ",".join(str(i) for ids in leg_labs.values() for i in ids)
    l_case = "CASE " + " ".join(f"WHEN itemid IN ({','.join(map(str, ids))}) THEN '{f}'" for f, ids in leg_labs.items()) + " END"
    labs_long = con.execute(f"""
        SELECT h.stay_id, feat,
               MIN(valuenum) AS vmin, MAX(valuenum) AS vmax,
               AVG(valuenum) AS vmean, STDDEV_SAMP(valuenum) AS vstd,
               ARG_MIN(valuenum, EPOCH(sub.charttime::TIMESTAMP - h.intime::TIMESTAMP)) AS vfirst,
               ARG_MAX(valuenum, EPOCH(sub.charttime::TIMESTAMP - h.intime::TIMESTAMP)) AS vlast,
               COUNT(valuenum) AS vcount
        FROM (
            SELECT l.hadm_id, l.valuenum, l.charttime, {l_case} AS feat
            FROM read_csv_auto('{lab_path}', header=true, delim=',', quote='"', ignore_errors=true, null_padding=true) l
            WHERE l.itemid IN ({all_l}) AND l.valuenum IS NOT NULL
        ) sub
        JOIN hadm_df h ON sub.hadm_id = h.hadm_id
        WHERE EPOCH(sub.charttime::TIMESTAMP - h.intime::TIMESTAMP) >= 0
          AND EPOCH(sub.charttime::TIMESTAMP - h.intime::TIMESTAMP) <= {cfg.observation_window_h * 3600}
        GROUP BY h.stay_id, feat
    """).fetchdf()
    con.close()

    labs_cols = {}
    l_idx = pd.Index(labs_long["stay_id"].unique(), name="stay_id")
    for feat in leg_labs:
        sub = labs_long[labs_long["feat"] == feat].set_index("stay_id")
        if len(sub) > 0:
            labs_cols[f"{feat}_min"] = sub["vmin"].reindex(l_idx)
            labs_cols[f"{feat}_max"] = sub["vmax"].reindex(l_idx)
            labs_cols[f"{feat}_mean"] = sub["vmean"].reindex(l_idx)
            labs_cols[f"{feat}_std"] = sub["vstd"].reindex(l_idx)
            labs_cols[f"{feat}_first"] = sub["vfirst"].reindex(l_idx)
            labs_cols[f"{feat}_last"] = sub["vlast"].reindex(l_idx)
            labs_cols[f"{feat}_delta"] = (sub["vlast"] - sub["vfirst"]).reindex(l_idx)
            labs_cols[f"{feat}_slope"] = ((sub["vlast"] - sub["vfirst"]) / cfg.observation_window_h).reindex(l_idx)
            labs_cols[f"{feat}_count"] = sub["vcount"].reindex(l_idx)
    labs_agg = pd.DataFrame(labs_cols, index=l_idx)
    del labs_long
    gc.collect()

    result = stays[["subject_id", "stay_id", "anchor_age", "gender", "hospital_expire_flag"]].copy()
    result = result.rename(columns={"anchor_age": "age", "hospital_expire_flag": "mortality"})
    result["gender"] = (result["gender"] == "M").astype(int)
    if len(vitals_agg) > 0:
        result = result.merge(vitals_agg, left_on="stay_id", right_index=True, how="left")
    if len(labs_agg) > 0:
        result = result.merge(labs_agg, left_on="stay_id", right_index=True, how="left")
    feat_cols = [c for c in result.columns if c not in ["subject_id", "stay_id", "mortality", "gender"]]
    result = result.dropna(subset=feat_cols, thresh=int(len(feat_cols) * 0.5)).reset_index(drop=True)
    result.to_parquet(cache_path, index=False)
    print(f"[ETL] Saved Legacy Track A: {len(result):,} stays, mort={result['mortality'].mean():.4f}")
    return result
