from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import QuantileTransformer

from utils import load_observed, ensure_outdir, PRACTICAL_PRIMARY, mean_ci_diff_welch

NUMERIC_COLUMNS = [
    "completion_time_s", "pre_theory", "post_theory", "osce_total", "clinical_reasoning",
    "oxygen_safety_humanistic", "practice_composite", "self_directed_learning", "learning_experience", "satisfaction",
]


def fit_rank_gaussian(group_df: pd.DataFrame, columns: list[str]):
    x = group_df[columns].to_numpy(dtype=float)
    n = len(group_df)
    ranks = np.apply_along_axis(lambda v: stats.rankdata(v, method="average"), 0, x)
    u = (ranks - 0.5) / n
    z = stats.norm.ppf(u)
    corr = np.corrcoef(z, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)
    return x, corr


def empirical_inverse(samples_u: np.ndarray, observed_x: np.ndarray) -> np.ndarray:
    out = np.zeros_like(samples_u)
    for j in range(samples_u.shape[1]):
        sorted_x = np.sort(observed_x[:, j])
        q = np.linspace(0, 1, len(sorted_x))
        out[:, j] = np.interp(samples_u[:, j], q, sorted_x)
    return out


def generate_group(group_df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    observed_x, corr = fit_rank_gaussian(group_df, NUMERIC_COLUMNS)
    n = len(group_df)
    # Stabilise covariance if needed.
    corr = corr + np.eye(corr.shape[0]) * 1e-6
    z = rng.multivariate_normal(mean=np.zeros(corr.shape[0]), cov=corr, size=n)
    u = stats.norm.cdf(z)
    gen_x = empirical_inverse(u, observed_x)
    gen = pd.DataFrame(gen_x, columns=NUMERIC_COLUMNS)
    for col in NUMERIC_COLUMNS:
        lo, hi = group_df[col].min(), group_df[col].max()
        gen[col] = gen[col].clip(lo, hi)
    gen["theory_gain"] = gen["post_theory"] - gen["pre_theory"]
    gen["group"] = group_df["group"].iloc[0]
    gen["student_id"] = [f"SYN_{group_df['group'].iloc[0]}_{i+1:03d}" for i in range(n)]
    return gen[["student_id", "group", "completion_time_s", "pre_theory", "post_theory", "theory_gain", "osce_total", "clinical_reasoning", "oxygen_safety_humanistic", "practice_composite", "self_directed_learning", "learning_experience", "satisfaction"]]


def one_pseudocohort(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.concat([generate_group(sub, rng) for _, sub in df.groupby("group")], ignore_index=True)


def smd(a, b):
    pooled = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    return (np.mean(a) - np.mean(b)) / pooled if pooled else np.nan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--iterations", type=int, default=1000)
    args = parser.parse_args()
    out = ensure_outdir(args.out)
    tables = ensure_outdir(out / "tables")
    df = load_observed(args.input)
    illustrative = one_pseudocohort(df, seed=2026)
    illustrative.to_csv(tables / "synthetic_illustrative_pseudocohort.csv", index=False)

    # Fidelity: synthetic vs observed SMD by group and variable.
    rows = []
    for group in ["Experimental", "Control"]:
        obs = df[df.group == group]
        syn = illustrative[illustrative.group == group]
        for col in NUMERIC_COLUMNS + ["theory_gain"]:
            rows.append({"group": group, "variable": col, "synthetic_vs_observed_smd": smd(syn[col], obs[col])})
    pd.DataFrame(rows).to_csv(tables / "synthetic_fidelity_smd.csv", index=False)

    mc_rows = []
    for k in range(args.iterations):
        pseudo = one_pseudocohort(df, seed=2026 + k + 1)
        exp = pseudo[pseudo.group == "Experimental"]
        con = pseudo[pseudo.group == "Control"]
        for col in PRACTICAL_PRIMARY + ["post_theory", "theory_gain"]:
            md, lo, hi, _ = mean_ci_diff_welch(exp[col].to_numpy(), con[col].to_numpy())
            t, p = stats.ttest_ind(exp[col], con[col], equal_var=False)
            mc_rows.append({
                "iteration": k + 1,
                "outcome": col,
                "mean_difference": md,
                "ci_low": lo,
                "ci_high": hi,
                "p_value": p,
                "positive_direction": md > 0,
                "significant_p_lt_0_05": p < 0.05,
            })
    mc = pd.DataFrame(mc_rows)
    mc.to_csv(tables / "synthetic_robustness_iterations.csv", index=False)
    summary = mc.groupby("outcome").agg(
        median_mean_difference=("mean_difference", "median"),
        p2_5=("mean_difference", lambda s: np.percentile(s, 2.5)),
        p97_5=("mean_difference", lambda s: np.percentile(s, 97.5)),
        positive_direction_rate=("positive_direction", "mean"),
        significant_rate=("significant_p_lt_0_05", "mean"),
    ).reset_index()
    summary.to_csv(tables / "synthetic_robustness_summary.csv", index=False)


if __name__ == "__main__":
    main()
