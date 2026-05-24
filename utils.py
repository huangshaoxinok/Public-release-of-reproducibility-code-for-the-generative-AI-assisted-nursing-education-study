from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

REQUIRED_COLUMNS = [
    "student_id", "group", "completion_time_s", "pre_theory", "post_theory", "theory_gain",
    "osce_total", "clinical_reasoning", "oxygen_safety_humanistic", "practice_composite",
    "self_directed_learning", "learning_experience", "satisfaction",
]

OUTCOME_COLUMNS = [
    "post_theory", "theory_gain", "osce_total", "clinical_reasoning",
    "oxygen_safety_humanistic", "practice_composite", "self_directed_learning",
    "learning_experience", "satisfaction",
]

PRACTICAL_PRIMARY = ["osce_total", "clinical_reasoning", "practice_composite"]


def load_observed(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input dataset not found: {path}")
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df.copy()
    df["group"] = df["group"].astype(str).str.strip()
    valid = {"Experimental", "Control"}
    if not set(df["group"]).issubset(valid):
        raise ValueError("group must contain only 'Experimental' and 'Control'")
    for col in REQUIRED_COLUMNS:
        if col not in ["student_id", "group"]:
            df[col] = pd.to_numeric(df[col], errors="raise")
    recomputed = df["post_theory"] - df["pre_theory"]
    mismatch = np.abs(recomputed - df["theory_gain"]) > 1e-6
    if mismatch.any():
        raise ValueError(f"theory_gain mismatch in {int(mismatch.sum())} rows; recompute before analysis")
    return df


def ensure_outdir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def hedges_g(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return np.nan
    sx2, sy2 = np.var(x, ddof=1), np.var(y, ddof=1)
    pooled = np.sqrt(((nx - 1) * sx2 + (ny - 1) * sy2) / (nx + ny - 2))
    if pooled == 0:
        return np.nan
    d = (np.mean(x) - np.mean(y)) / pooled
    correction = 1 - 3 / (4 * (nx + ny) - 9)
    return d * correction


def mean_ci_diff_welch(x: np.ndarray, y: np.ndarray, alpha: float = 0.05):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    nx, ny = len(x), len(y)
    md = np.mean(x) - np.mean(y)
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    se = np.sqrt(vx / nx + vy / ny)
    if se == 0:
        return md, np.nan, np.nan, np.nan
    df = (vx / nx + vy / ny) ** 2 / ((vx / nx) ** 2 / (nx - 1) + (vy / ny) ** 2 / (ny - 1))
    crit = stats.t.ppf(1 - alpha / 2, df)
    return md, md - crit * se, md + crit * se, df


def bh_adjust(p_values):
    arr = np.asarray([np.nan if p is None else p for p in p_values], dtype=float)
    mask = ~np.isnan(arr)
    q = np.full_like(arr, np.nan, dtype=float)
    if mask.any():
        q[mask] = multipletests(arr[mask], method="fdr_bh")[1]
    return q
