from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RepeatedKFold, cross_val_predict
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.linear_model import ElasticNetCV, BayesianRidge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.inspection import permutation_importance

from utils import load_observed, ensure_outdir

FEATURE_SETS = {
    "pre_group": ["group", "pre_theory"],
    "implementation": ["group", "completion_time_s", "pre_theory", "post_theory", "theory_gain", "self_directed_learning", "learning_experience"],
    "assessment_integrated": ["group", "completion_time_s", "pre_theory", "post_theory", "theory_gain", "self_directed_learning", "learning_experience", "clinical_reasoning", "oxygen_safety_humanistic"],
    "leakage_diagnostic_only": ["group", "completion_time_s", "pre_theory", "post_theory", "theory_gain", "self_directed_learning", "learning_experience", "clinical_reasoning", "oxygen_safety_humanistic", "practice_composite"],
}

MODELS = {
    "elastic_net": ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], cv=5, random_state=2026),
    "bayesian_ridge": BayesianRidge(),
    "random_forest": RandomForestRegressor(n_estimators=500, random_state=2026, min_samples_leaf=3),
    "extra_trees": ExtraTreesRegressor(n_estimators=500, random_state=2026, min_samples_leaf=3),
    "gradient_boosting": GradientBoostingRegressor(random_state=2026),
}


def make_pipeline(features, model):
    categorical = [c for c in features if c == "group"]
    numeric = [c for c in features if c != "group"]
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical),
        ("num", StandardScaler(), numeric),
    ])
    return Pipeline([("preprocess", pre), ("model", model)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = ensure_outdir(args.out)
    tables = ensure_outdir(out / "tables")
    df = load_observed(args.input)
    y = df["osce_total"].to_numpy()
    cv = RepeatedKFold(n_splits=5, n_repeats=20, random_state=2026)
    rows = []
    pred_frames = []
    best = {}
    for fs_name, features in FEATURE_SETS.items():
        X = df[features]
        for model_name, model in MODELS.items():
            pipe = make_pipeline(features, model)
            pred = cross_val_predict(pipe, X, y, cv=cv)
            rmse = mean_squared_error(y, pred, squared=False)
            rows.append({
                "feature_set": fs_name,
                "model": model_name,
                "r2": r2_score(y, pred),
                "mae": mean_absolute_error(y, pred),
                "rmse": rmse,
            })
            pred_frames.append(pd.DataFrame({
                "student_id": df["student_id"],
                "feature_set": fs_name,
                "model": model_name,
                "observed_osce_total": y,
                "cv_predicted_osce_total": pred,
            }))
    metrics = pd.DataFrame(rows).sort_values(["feature_set", "r2"], ascending=[True, False])
    metrics.to_csv(tables / "model_audit_all_metrics.csv", index=False)
    pd.concat(pred_frames, ignore_index=True).to_csv(tables / "model_audit_cv_predictions.csv", index=False)
    best_rows = metrics.loc[metrics.groupby("feature_set")["r2"].idxmax()].reset_index(drop=True)
    best_rows.to_csv(tables / "model_audit_best_by_feature_set.csv", index=False)

    # Permutation importance for the main reportable assessment-integrated model.
    main_features = FEATURE_SETS["assessment_integrated"]
    best_model_name = best_rows.loc[best_rows.feature_set == "assessment_integrated", "model"].iloc[0]
    pipe = make_pipeline(main_features, MODELS[best_model_name])
    pipe.fit(df[main_features], y)
    result = permutation_importance(pipe, df[main_features], y, n_repeats=100, random_state=2026)
    importance = pd.DataFrame({
        "feature": main_features,
        "importance_mean": result.importances_mean,
        "importance_sd": result.importances_std,
    }).sort_values("importance_mean", ascending=False)
    importance.to_csv(tables / "permutation_importance_assessment_integrated.csv", index=False)


if __name__ == "__main__":
    main()
