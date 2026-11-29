"""Train and tune a Random Forest with subject-wise splits.

Run from the repo root:  python models/train_rf.py

Outputs
  evaluation/predictions/rf.csv     out-of-fold predictions, all 22 features
                                    (name, subject, y_true, y_proba, fold) -> read by evaluate.py
  results/rf_praat_oof.csv          same, but only the 15 features Praat measures directly
  results/rf_preds.csv              predictions on the shared data/test.csv split (like svm_preds.csv)
  results/rf_importance.csv         feature importances
  models/rf.pkl                     trained on data/train.csv only (same protocol as svm.pkl)
  models/rf_full.pkl                trained on ALL recordings (candidate for the live API)

Why two feature sets: the live extractor measures 15 features directly but only approximates
the other 7 (see models/extract_features.py). If the forest relies on those 7, live predictions
can be worse than the dataset numbers suggest, so we report both.

Tuning is NESTED: parameters are chosen by an inner subject-grouped CV that only sees the
outer training folds, so the out-of-fold predictions are not tuned on their own test data.
"""
import itertools
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

SPLIT_SEED, N_FOLDS = 42, 5          # same as train_mlp.py
FEATURES = json.load(open("models/features.json"))
PRAAT_FEATURES = [f for f in FEATURES if f not in
                  ("NHR", "spread1", "spread2", "PPE", "RPDE", "DFA", "D2")]
GRID = {
    "max_depth": [3, 5, None],
    "min_samples_leaf": [1, 3, 5],
    "max_features": ["sqrt", 0.5],
}
N_TREES = 300


def make_rf(params, seed=SPLIT_SEED):
    return RandomForestClassifier(n_estimators=N_TREES, class_weight="balanced_subsample",
                                  n_jobs=-1, random_state=seed, **params)


def param_list():
    keys = list(GRID)
    return [dict(zip(keys, v)) for v in itertools.product(*GRID.values())]


def tune(X, y, groups):
    """Pick params by subject-grouped CV AUC on (X, y) only."""
    best, best_auc = None, -1
    cv = GroupKFold(n_splits=3)
    for params in param_list():
        aucs = []
        for tr, va in cv.split(X, y, groups):
            if len(set(y[va])) < 2:
                continue
            m = make_rf(params).fit(X.iloc[tr], y[tr])
            aucs.append(roc_auc_score(y[va], m.predict_proba(X.iloc[va])[:, 1]))
        auc = np.mean(aucs)
        if auc > best_auc:
            best, best_auc = params, auc
    return best, best_auc


def nested_oof(df, cols):
    X, y, groups = df[cols], df["status"].to_numpy(), df["subject"].to_numpy()
    folds = list(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SPLIT_SEED)
                 .split(X, y, groups))
    proba, fold_id, chosen = np.zeros(len(y)), np.zeros(len(y), int), []
    for k, (tr, te) in enumerate(folds):
        assert not set(groups[tr]) & set(groups[te]), "Subject leakage!"
        params, _ = tune(X.iloc[tr], y[tr], groups[tr])
        chosen.append(params)
        proba[te] = make_rf(params).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        fold_id[te] = k
        print(f"  fold {k}: chose {params}")
    return proba, fold_id, chosen


def report(label, df, proba):
    y = df["status"].to_numpy()
    pred = (proba >= 0.5).astype(int)
    subj = pd.DataFrame({"s": df["subject"], "y": y, "p": proba}).groupby("s").mean()
    print(f"{label:22s} recording: AUC {roc_auc_score(y, proba):.3f}  acc {accuracy_score(y, pred):.3f}"
          f"  bal-acc {balanced_accuracy_score(y, pred):.3f} | "
          f"subject: AUC {roc_auc_score(subj['y'].round(), subj['p']):.3f}")


def main():
    df = pd.read_csv("data/parkinsons.data")
    df["subject"] = df["name"].str.extract(r"_(S\d+)_")[0]
    assert df["subject"].notna().all()
    print(f"{len(df)} recordings, {df['subject'].nunique()} subjects; "
          f"baseline (always Parkinson's) = {df['status'].mean():.3f}")

    Path("evaluation/predictions").mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    # ---- nested out-of-fold evaluation, two feature sets
    for label, cols, out in [("RF all 22 features", FEATURES, "evaluation/predictions/rf.csv"),
                             ("RF Praat-only (15)", PRAAT_FEATURES, "results/rf_praat_oof.csv")]:
        print(label)
        proba, fold_id, _ = nested_oof(df, cols)
        pd.DataFrame({"name": df["name"], "subject": df["subject"], "y_true": df["status"],
                      "y_proba": proba, "fold": fold_id}).to_csv(out, index=False)
        report(label, df, proba)

    # ---- shared train/test split from data/prep.py (same protocol as svm/logreg)
    train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    params, cv_auc = tune(train[FEATURES], train["status"].to_numpy(), train["subject"].to_numpy())
    print(f"Shared split: best params {params} (inner CV AUC {cv_auc:.3f})")
    rf = make_rf(params).fit(train[FEATURES], train["status"])
    p_test = rf.predict_proba(test[FEATURES])[:, 1]
    print(f"  test ({len(test)} recordings, {test['subject'].nunique()} subjects): "
          f"AUC {roc_auc_score(test['status'], p_test):.3f}  "
          f"acc {accuracy_score(test['status'], p_test >= 0.5):.3f}")
    pd.DataFrame({"subject": test["subject"], "y_true": test["status"],
                  "y_pred": (p_test >= 0.5).astype(int), "y_prob": p_test}
                 ).to_csv("results/rf_preds.csv", index=False)
    joblib.dump(rf, "models/rf.pkl")

    # ---- deployment model on everything, params tuned on everything
    params_all, _ = tune(df[FEATURES], df["status"].to_numpy(), df["subject"].to_numpy())
    full = make_rf(params_all).fit(df[FEATURES], df["status"])
    joblib.dump(full, "models/rf_full.pkl")
    pd.DataFrame({"feature": FEATURES, "importance": full.feature_importances_}
                 ).sort_values("importance", ascending=False).to_csv("results/rf_importance.csv", index=False)
    print("Top features:", ", ".join(pd.read_csv("results/rf_importance.csv")["feature"][:5]))
    print("Saved models/rf.pkl, models/rf_full.pkl")


if __name__ == "__main__":
    main()
