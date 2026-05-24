from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

from utils import load_observed, ensure_outdir, OUTCOME_COLUMNS, hedges_g, mean_ci_diff_welch, bh_adjust


def group_summary(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for col in columns:
        for group, sub in df.groupby("group"):
            rows.append({
                "variable": col,
                "group": group,
                "n": len(sub),
                "mean": sub[col].mean(),
                "sd": sub[col].std(ddof=1),
                "missing": sub[col].isna().sum(),
            })
    return pd.DataFrame(rows)


def between_group_tests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    exp = df[df.group == "Experimental"]
    con = df[df.group == "Control"]
    p_values = []
    for col in OUTCOME_COLUMNS:
        x, y = exp[col].to_numpy(), con[col].to_numpy()
        if np.nanstd(x) == 0 and np.nanstd(y) == 0:
            p = np.nan
            stat = np.nan
        else:
            stat, p = stats.ttest_ind(x, y, equal_var=False, nan_policy="omit")
        md, lo, hi, _ = mean_ci_diff_welch(x, y)
        p_values.append(p)
        rows.append({
            "outcome": col,
            "experimental_mean": np.nanmean(x),
            "experimental_sd": np.nanstd(x, ddof=1),
            "control_mean": np.nanmean(y),
            "control_sd": np.nanstd(y, ddof=1),
            "mean_difference": md,
            "ci_low": lo,
            "ci_high": hi,
            "welch_t": stat,
            "p_value": p,
            "hedges_g": hedges_g(x, y),
        })
    out = pd.DataFrame(rows)
    out["fdr_q_value"] = bh_adjust(out["p_value"])
    return out


def paired_theory_tests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group, sub in df.groupby("group"):
        diff = sub["post_theory"] - sub["pre_theory"]
        t, p = stats.ttest_rel(sub["post_theory"], sub["pre_theory"], nan_policy="omit")
        se = diff.std(ddof=1) / np.sqrt(len(diff))
        ci = stats.t.interval(0.95, len(diff) - 1, loc=diff.mean(), scale=se)
        rows.append({
            "group": group,
            "n": len(sub),
            "pre_mean": sub["pre_theory"].mean(),
            "pre_sd": sub["pre_theory"].std(ddof=1),
            "post_mean": sub["post_theory"].mean(),
            "post_sd": sub["post_theory"].std(ddof=1),
            "gain_mean": diff.mean(),
            "gain_sd": diff.std(ddof=1),
            "gain_ci_low": ci[0],
            "gain_ci_high": ci[1],
            "paired_t": t,
            "p_value": p,
            "cohen_dz": diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) else np.nan,
        })
    return pd.DataFrame(rows)


def adjusted_models(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    work = df.copy()
    work["group_binary"] = (work["group"] == "Experimental").astype(int)
    for col in OUTCOME_COLUMNS[:-1]:  # satisfaction may be non-estimable due to zero variance
        formula = f"{col} ~ group_binary + pre_theory + completion_time_s"
        model = smf.ols(formula, data=work).fit(cov_type="HC3")
        ci = model.conf_int().loc["group_binary"].tolist()
        rows.append({
            "outcome": col,
            "adjusted_group_coefficient": model.params.get("group_binary", np.nan),
            "ci_low": ci[0],
            "ci_high": ci[1],
            "robust_p_value": model.pvalues.get("group_binary", np.nan),
            "adjusted_r2": model.rsquared_adj,
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = ensure_outdir(args.out)
    tables = ensure_outdir(out / "tables")
    df = load_observed(args.input)
    group_summary(df, ["completion_time_s", "pre_theory"] + OUTCOME_COLUMNS).to_csv(tables / "group_summary.csv", index=False)
    paired_theory_tests(df).to_csv(tables / "paired_theory_tests.csv", index=False)
    between_group_tests(df).to_csv(tables / "between_group_tests.csv", index=False)
    adjusted_models(df).to_csv(tables / "adjusted_models.csv", index=False)


if __name__ == "__main__":
    main()
