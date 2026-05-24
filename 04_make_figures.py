from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from utils import ensure_outdir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="Pipeline output directory containing tables/")
    args = parser.parse_args()
    out = Path(args.out)
    figs = ensure_outdir(out / "figures")
    tables = out / "tables"

    pred_path = tables / "model_audit_cv_predictions.csv"
    if pred_path.exists():
        pred = pd.read_csv(pred_path)
        main_pred = pred[(pred.feature_set == "assessment_integrated")]
        # Keep the best-model rows if multiple models are present.
        metrics = pd.read_csv(tables / "model_audit_all_metrics.csv")
        best_model = metrics[metrics.feature_set == "assessment_integrated"].sort_values("r2", ascending=False).iloc[0]["model"]
        main_pred = main_pred[main_pred.model == best_model]
        plt.figure(figsize=(5, 5))
        plt.scatter(main_pred["observed_osce_total"], main_pred["cv_predicted_osce_total"])
        plt.xlabel("Observed OSCE total")
        plt.ylabel("Cross-validated predicted OSCE total")
        plt.title("Observed versus predicted OSCE total")
        plt.tight_layout()
        plt.savefig(figs / "figure3a_observed_vs_predicted_osce.png", dpi=300)
        plt.close()

    imp_path = tables / "permutation_importance_assessment_integrated.csv"
    if imp_path.exists():
        imp = pd.read_csv(imp_path).sort_values("importance_mean")
        plt.figure(figsize=(6, 4))
        plt.barh(imp["feature"], imp["importance_mean"], xerr=imp["importance_sd"])
        plt.xlabel("Permutation importance")
        plt.title("Feature importance for OSCE prediction")
        plt.tight_layout()
        plt.savefig(figs / "figure3b_permutation_importance.png", dpi=300)
        plt.close()

    rob_path = tables / "synthetic_robustness_iterations.csv"
    if rob_path.exists():
        rob = pd.read_csv(rob_path)
        focus = rob[rob.outcome.isin(["osce_total", "clinical_reasoning", "practice_composite"])]
        labels = ["osce_total", "clinical_reasoning", "practice_composite"]
        data = [focus[focus.outcome == x]["mean_difference"] for x in labels]
        plt.figure(figsize=(8, 5))
        plt.boxplot(data, labels=["OSCE total", "Clinical reasoning", "Practical competence"])
        plt.axhline(0, linestyle="--")
        plt.ylabel("Experimental-control mean difference")
        plt.title("Simulation-augmented robustness of primary practical outcomes")
        plt.tight_layout()
        plt.savefig(figs / "figure_s1_simulation_robustness.png", dpi=300)
        plt.close()

    fid_path = tables / "synthetic_fidelity_smd.csv"
    if fid_path.exists():
        fid = pd.read_csv(fid_path).copy()
        fid["label"] = fid["group"].str[:3] + " " + fid["variable"]
        fid = fid.sort_values("synthetic_vs_observed_smd")
        plt.figure(figsize=(8, max(4, len(fid) * 0.25)))
        plt.barh(fid["label"], fid["synthetic_vs_observed_smd"])
        plt.axvline(0, linestyle="--")
        plt.axvline(-0.10, linestyle=":")
        plt.axvline(0.10, linestyle=":")
        plt.xlabel("Synthetic vs observed standardized mean difference")
        plt.title("Fidelity check for selected variables")
        plt.tight_layout()
        plt.savefig(figs / "figure_s2_synthetic_fidelity.png", dpi=300)
        plt.close()


if __name__ == "__main__":
    main()
