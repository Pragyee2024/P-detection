"""Fit linear surrogates for features that have no standard open-source definition.

NHR, spread1 and spread2 come from the original Oxford (Little et al.) toolchain,
which is not available. We approximate them from features we CAN measure on a live
recording, using the same dataset the models are trained on.

Run from the repo root:  python models/fit_surrogates.py
Output: models/surrogates.json   (used by models/extract_features.py)

Fidelity is reported with subject-grouped CV R^2. spread2 is a weak surrogate.
"""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict

df = pd.read_csv("data/parkinsons.data")
groups = df["name"].str.extract(r"_(S\d+)_")[0]

# Inputs: the extractor computes the same quantities from audio.
inputs = pd.DataFrame({
    "log_jitter": np.log(df["MDVP:Jitter(%)"]),
    "log_shimmer": np.log(df["MDVP:Shimmer"]),
    "hnr": df["HNR"],
    "log_f0_range": np.log((df["MDVP:Fhi(Hz)"] - df["MDVP:Flo(Hz)"]) / df["MDVP:Fo(Hz)"]),
    "log_f0": np.log(df["MDVP:Fo(Hz)"]),
    "ppe": df["PPE"],
})

SPECS = {  # target name -> (target series, input columns, log-target?)
    "NHR": (np.log(df["NHR"]), ["hnr"], True),
    "spread1": (df["spread1"], list(inputs.columns), False),
    "spread2": (df["spread2"], list(inputs.columns), False),
}

out = {}
for name, (y, cols, is_log) in SPECS.items():
    X = inputs[cols]
    cvp = cross_val_predict(LinearRegression(), X, y, groups=groups, cv=GroupKFold(5))
    r2 = r2_score(y, cvp)
    m = LinearRegression().fit(X, y)
    lo, hi = (float(df[name].min()), float(df[name].max()))
    out[name] = {"inputs": cols, "coef": m.coef_.tolist(), "intercept": float(m.intercept_),
                 "log_target": is_log, "clip": [lo, hi], "grouped_cv_r2": round(float(r2), 3)}
    print(f"{name:8s} grouped-CV R^2 = {r2:.3f}  inputs={cols}")

json.dump(out, open("models/surrogates.json", "w"), indent=2)
print("Saved models/surrogates.json")
