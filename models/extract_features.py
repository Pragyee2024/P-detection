"""Turn a sustained-vowel recording into the 22 features used by the dataset.

    from models.extract_features import extract_features, extract_with_warnings

    feats = extract_features("recording.wav")            # dict, in features.json order
    feats, warnings = extract_with_warnings("rec.wav")   # plus a list of warning strings

Bad audio raises AudioError (a ValueError) with a message that is safe to show to the user,
so the API can return it as {"error": ...} with HTTP 400.

HOW EACH FEATURE IS OBTAINED
  Measured directly with Praat (parselmouth):
    MDVP:Fo/Fhi/Flo, Jitter (5 features), Shimmer (6 features), HNR
  Implemented from the literature (Little et al. 2007/2009), approximate:
    PPE, RPDE, DFA, D2
  Surrogates fitted on the dataset (see models/fit_surrogates.py), approximate:
    NHR, spread1, spread2
The dataset values came from a different (proprietary) toolchain, so live values will not match
exactly. Validate on real recordings and check them against the dataset ranges.
"""
import json
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- settings
HERE = Path(__file__).resolve().parent
FEATURES = json.load(open(HERE / "features.json", encoding="utf-8"))
SURROGATES = json.load(open(HERE / "surrogates.json", encoding="utf-8"))

SR = 44100                 # the dataset was recorded at 44.1 kHz
NL_SR = 11025              # sample rate used for the nonlinear measures (cheaper)
F0_FLOOR, F0_CEIL = 75.0, 500.0
MIN_SECONDS = 2.0          # voiced audio needed after trimming and edge removal
MAX_ANALYSIS_SECONDS = 5.0  # analyse the middle of long takes
EDGE_SECONDS = 0.25        # onset/offset of a vowel is unstable; skip it
REF_F0 = 127.14            # Hz, PPE reference (Little 2009)
RNG = np.random.default_rng(0)  # fixed seed so the same file always gives the same output


class AudioError(ValueError):
    """The recording cannot be analysed. The message is meant for the end user."""


# ---------------------------------------------------------------- loading
def load_audio(audio_file):
    import librosa
    try:
        y, sr = librosa.load(str(audio_file), sr=None, mono=True)
    except Exception as exc:  # unreadable or unsupported format
        raise AudioError("Could not read the audio file. Please upload a WAV recording.") from exc
    if y.size == 0:
        raise AudioError("The audio file is empty.")
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y.astype(np.float64), SR


def preprocess(y, sr, warnings):
    import librosa
    raw_seconds = len(y) / sr
    if raw_seconds < 5.0:
        raise AudioError("Audio too short. Please record at least 5 seconds.")
    y = y - np.mean(y)
    peak = float(np.max(np.abs(y)))
    if peak < 1e-4:
        raise AudioError("The recording is silent. Check the microphone and try again.")
    if peak >= 0.99:
        warnings.append("The recording is clipped (too loud). Move away from the microphone.")
    y = y / peak
    trimmed, _ = librosa.effects.trim(y, top_db=35)
    if len(trimmed) / sr < raw_seconds * 0.5:
        warnings.append("A lot of silence was removed from the recording.")
    edge = int(EDGE_SECONDS * sr)
    if len(trimmed) > 2 * edge + MIN_SECONDS * sr:
        trimmed = trimmed[edge:-edge]
    if len(trimmed) / sr < MIN_SECONDS:
        raise AudioError("Not enough voiced sound. Please hold a steady 'aaah' for at least 5 seconds.")
    max_len = int(MAX_ANALYSIS_SECONDS * sr)
    if len(trimmed) > max_len:
        s = (len(trimmed) - max_len) // 2
        trimmed = trimmed[s:s + max_len]
    rms = float(np.sqrt(np.mean(trimmed ** 2)))
    if rms < 0.02:
        warnings.append("The recording is very quiet. Move closer to the microphone.")
    return trimmed


# ---------------------------------------------------------------- Praat measures
def praat_features(y, sr, warnings):
    import parselmouth
    from parselmouth.praat import call

    snd = parselmouth.Sound(y, sampling_frequency=sr)

    pitch = snd.to_pitch(pitch_floor=F0_FLOOR, pitch_ceiling=F0_CEIL)
    f0 = pitch.selected_array["frequency"]
    f0 = f0[f0 > 0]
    if len(f0) < 20:
        raise AudioError("No steady voice detected. Please hold a clear 'aaah'.")
    voiced_frac = len(f0) / max(1, pitch.get_number_of_frames())
    if voiced_frac < 0.6:
        warnings.append("Voice was unclear or interrupted for part of the recording.")
    fo = float(np.mean(f0))
    # percentiles instead of raw min/max: one octave-error frame would otherwise dominate
    fhi, flo = float(np.percentile(f0, 98)), float(np.percentile(f0, 2))

    pp = call(snd, "To PointProcess (periodic, cc)", F0_FLOOR, F0_CEIL)
    n_pts = call(pp, "Get number of points")
    if n_pts < 40:
        raise AudioError("Could not detect enough voice cycles. Please hold a clear 'aaah'.")

    a = (0, 0, 0.0001, 0.02, 1.3)
    jit_local = call(pp, "Get jitter (local)", *a)
    jit_abs = call(pp, "Get jitter (local, absolute)", *a)
    jit_rap = call(pp, "Get jitter (rap)", *a)
    jit_ppq = call(pp, "Get jitter (ppq5)", *a)
    jit_ddp = call(pp, "Get jitter (ddp)", *a)

    b = (0, 0, 0.0001, 0.02, 1.3, 1.6)
    sh_local = call([snd, pp], "Get shimmer (local)", *b)
    sh_db = call([snd, pp], "Get shimmer (local_dB)", *b)
    sh_apq3 = call([snd, pp], "Get shimmer (apq3)", *b)
    sh_apq5 = call([snd, pp], "Get shimmer (apq5)", *b)
    sh_apq11 = call([snd, pp], "Get shimmer (apq11)", *b)
    sh_dda = call([snd, pp], "Get shimmer (dda)", *b)

    harm = call(snd, "To Harmonicity (cc)", 0.01, F0_FLOOR, 0.1, 1.0)
    hnr = call(harm, "Get mean", 0, 0)

    vals = [jit_local, jit_abs, jit_rap, jit_ppq, jit_ddp, sh_local, sh_db,
            sh_apq3, sh_apq5, sh_apq11, sh_dda, hnr]
    if any(v is None or not np.isfinite(v) for v in vals):
        raise AudioError("Could not measure the voice reliably. Please try a clearer recording.")

    # glottal cycle lengths, used by PPE
    times = np.array([call(pp, "Get time from index", i) for i in range(1, n_pts + 1)])
    periods = np.diff(times)
    ok = (periods > 1.0 / F0_CEIL) & (periods < 1.0 / F0_FLOOR)
    f0_cycles = 1.0 / periods[ok]

    return {
        "MDVP:Fo(Hz)": fo, "MDVP:Fhi(Hz)": fhi, "MDVP:Flo(Hz)": flo,
        "MDVP:Jitter(%)": jit_local, "MDVP:Jitter(Abs)": jit_abs,
        "MDVP:RAP": jit_rap, "MDVP:PPQ": jit_ppq, "Jitter:DDP": jit_ddp,
        "MDVP:Shimmer": sh_local, "MDVP:Shimmer(dB)": sh_db,
        "Shimmer:APQ3": sh_apq3, "Shimmer:APQ5": sh_apq5, "MDVP:APQ": sh_apq11,
        "Shimmer:DDA": sh_dda, "HNR": hnr,
    }, f0_cycles


# ---------------------------------------------------------------- nonlinear measures
def ppe(f0_cycles):
    """Pitch period entropy (Little 2009): entropy of the whitened, semitone-scaled F0 sequence."""
    if len(f0_cycles) < 30:
        return float("nan")
    semis = 12.0 * np.log2(f0_cycles / REF_F0)
    semis = semis - semis.mean()
    # whiten with a low-order linear predictor to remove slow, intentional drift
    order = 2
    X = np.column_stack([semis[order - k - 1:len(semis) - k - 1] for k in range(order)])
    target = semis[order:]
    coef, *_ = np.linalg.lstsq(X, target, rcond=None)
    resid = target - X @ coef
    # discretise on a fixed grid so values are comparable between recordings
    edges = np.linspace(-3.0, 3.0, 61)          # 0.1 semitone bins
    hist, _ = np.histogram(np.clip(resid, -3.0, 3.0), bins=edges)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(len(edges) - 1))


def _downsample(y, sr):
    from scipy.signal import resample_poly
    g = np.gcd(int(sr), NL_SR)
    z = resample_poly(y, NL_SR // g, int(sr) // g)
    return (z - z.mean()) / (z.std() + 1e-12)


def dfa(x, fs, fo=None):
    """Detrended fluctuation analysis scaling exponent of the waveform."""
    prof = np.cumsum(x - x.mean())
    n_total = len(prof)
    # fixed range in absolute time (~0.7-7 ms at 11 kHz) so values are comparable between
    # recordings. NOT calibrated against the original dataset toolchain; check on real audio.
    lo, hi = 8, 80
    if n_total < hi * 8:
        return float("nan")
    scales = np.unique(np.logspace(np.log10(lo), np.log10(hi), 14).astype(int))
    flucts = []
    for n in scales:
        k = n_total // n
        seg = prof[:k * n].reshape(k, n)
        t = np.arange(n)
        t = t - t.mean()
        slope = (seg * t).sum(1) / (t ** 2).sum()
        resid = seg - seg.mean(1, keepdims=True) - slope[:, None] * t
        flucts.append(np.sqrt((resid ** 2).mean()))
    return float(np.polyfit(np.log(scales), np.log(flucts), 1)[0])


def _embed(x, m, tau):
    n = len(x) - (m - 1) * tau
    return np.column_stack([x[i * tau:i * tau + n] for i in range(m)])


def rpde(x, fs, fo, m=4, radius=0.12, n_ref=400):
    """Recurrence period density entropy, normalised to [0, 1]."""
    from scipy.spatial import cKDTree
    t0 = max(4, int(round(fs / fo)))
    tau = max(1, t0 // 4)
    emb = _embed(x, m, tau)
    t_max = 6 * t0
    tree = cKDTree(emb)
    refs = np.linspace(0, len(emb) - t_max - 2, n_ref).astype(int)
    r = radius * np.sqrt(m)                  # x has unit variance
    times = []
    for i in refs:
        nb = np.sort(np.asarray(tree.query_ball_point(emb[i], r)))
        nb = nb[(nb > i) & (nb <= i + t_max)]
        if nb.size == 0:
            continue
        # skip the initial run of neighbours (still inside the ball), take the first re-entry
        gaps = np.flatnonzero(np.diff(np.concatenate(([i], nb))) > 1)
        if gaps.size:
            times.append(nb[gaps[0]] - i)
    if len(times) < 20:
        return float("nan")
    hist = np.bincount(times, minlength=t_max + 1)[1:].astype(float)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(np.clip(-(p * np.log(p)).sum() / np.log(t_max), 0.0, 1.0))


def d2(x, fs, fo, m=5, n_pts=1500):
    """Correlation dimension (Grassberger-Procaccia slope over a fixed quantile range)."""
    from scipy.spatial.distance import pdist
    t0 = max(4, int(round(fs / fo)))
    tau = max(1, t0 // 4)
    emb = _embed(x, m, tau)
    idx = np.linspace(0, len(emb) - 1, n_pts).astype(int)
    dist = pdist(emb[idx])
    dist = dist[dist > 0]
    qs = np.array([0.01, 0.02, 0.05, 0.1, 0.2])
    rs = np.quantile(dist, qs)
    if np.any(np.diff(np.log(rs)) <= 0):
        return float("nan")
    return float(np.polyfit(np.log(rs), np.log(qs), 1)[0])


# ---------------------------------------------------------------- surrogates
def surrogate(name, base):
    s = SURROGATES[name]
    inputs = {
        "log_jitter": np.log(base["MDVP:Jitter(%)"]),
        "log_shimmer": np.log(base["MDVP:Shimmer"]),
        "hnr": base["HNR"],
        "log_f0_range": np.log(max((base["MDVP:Fhi(Hz)"] - base["MDVP:Flo(Hz)"]) / base["MDVP:Fo(Hz)"], 1e-3)),
        "log_f0": np.log(base["MDVP:Fo(Hz)"]),
        "ppe": base["PPE"],
    }
    v = s["intercept"] + sum(c * inputs[k] for c, k in zip(s["coef"], s["inputs"]))
    if s["log_target"]:
        v = np.exp(v)
    return float(np.clip(v, *s["clip"]))


# ---------------------------------------------------------------- public API
def extract_with_warnings(audio_file):
    """Return (features_dict_in_features.json_order, warnings_list)."""
    warnings = []
    y, sr = load_audio(audio_file)
    y = preprocess(y, sr, warnings)
    feats, f0_cycles = praat_features(y, sr, warnings)

    feats["PPE"] = ppe(f0_cycles)
    x = _downsample(y, sr)
    fo = feats["MDVP:Fo(Hz)"]
    feats["DFA"] = dfa(x, NL_SR, fo)
    feats["RPDE"] = rpde(x, NL_SR, fo)
    feats["D2"] = d2(x, NL_SR, fo)
    if any(not np.isfinite(feats[k]) for k in ("PPE", "DFA", "RPDE", "D2")):
        raise AudioError("The recording was too unsteady to analyse. Please try again.")

    feats["NHR"] = surrogate("NHR", feats)
    feats["spread1"] = surrogate("spread1", feats)
    feats["spread2"] = surrogate("spread2", feats)

    out = {k: float(feats[k]) for k in FEATURES}
    warnings.extend(out_of_range_warnings(out))
    return out, warnings


def extract_features(audio_file):
    """Return the 22 features as a dict, in the order of models/features.json."""
    return extract_with_warnings(audio_file)[0]


# ---------------------------------------------------------------- sanity check vs dataset
_RANGES = None


def out_of_range_warnings(feats):
    """Warn if a feature is far outside what the training data contains."""
    global _RANGES
    if _RANGES is None:
        import pandas as pd
        data = pd.read_csv(HERE.parent / "data" / "parkinsons.data")
        _RANGES = {c: (data[c].min(), data[c].max()) for c in FEATURES}
    bad = []
    for k, v in feats.items():
        lo, hi = _RANGES[k]
        span = hi - lo
        if v < lo - 0.5 * span or v > hi + 0.5 * span:
            bad.append(k)
    if len(bad) >= 3:
        return ["Several measurements are outside the range seen in the training data "
                f"({', '.join(bad[:4])}...). Results may be unreliable."]
    return []


if __name__ == "__main__":
    import sys
    f, w = extract_with_warnings(sys.argv[1])
    print(json.dumps(f, indent=2))
    print("warnings:", w)
