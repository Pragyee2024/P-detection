"""Check the audio extractor on real recordings from your group.

Usage (repo root):
    python models/validate_extractor.py recordings/            # folder of .wav files
    python models/validate_extractor.py a.wav b.wav

Writes results/extractor_validation.csv (one row per recording) and prints, per feature,
how many recordings fall outside the dataset's range and the median live value vs the
dataset's healthy and Parkinson's medians. Features that are often out of range are the
ones to distrust (or drop: train_rf.py already reports a Praat-only model for that case).
Record 3-5 takes of a steady 'aaah' (5-10 s, quiet room, phone or laptop mic) per person.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.extract_features import AudioError, FEATURES, extract_with_warnings  # noqa: E402

paths = []
for a in sys.argv[1:]:
    p = Path(a)
    paths += sorted(p.glob("*.wav")) + sorted(p.glob("*.flac")) if p.is_dir() else [p]
if not paths:
    sys.exit(__doc__)

rows = []
for p in paths:
    try:
        feats, warns = extract_with_warnings(p)
        rows.append({"file": p.name, **feats, "warnings": "; ".join(warns)})
    except AudioError as e:
        print(f"{p.name}: REJECTED - {e}")
if not rows:
    sys.exit("No recording could be analysed.")

live = pd.DataFrame(rows)
Path("results").mkdir(exist_ok=True)
live.to_csv("results/extractor_validation.csv", index=False)

ds = pd.read_csv("data/parkinsons.data")
summary = []
for f in FEATURES:
    lo, hi = ds[f].min(), ds[f].max()
    out = int(((live[f] < lo) | (live[f] > hi)).sum())
    summary.append({"feature": f, "live_median": live[f].median(),
                    "healthy_median": ds.loc[ds.status == 0, f].median(),
                    "parkinson_median": ds.loc[ds.status == 1, f].median(),
                    "dataset_min": lo, "dataset_max": hi, "n_outside": f"{out}/{len(live)}"})
pd.set_option("display.width", 220, "display.float_format", "{:.4g}".format)
print(pd.DataFrame(summary).to_string(index=False))
print(f"\n{len(live)} recordings analysed. Saved results/extractor_validation.csv")
