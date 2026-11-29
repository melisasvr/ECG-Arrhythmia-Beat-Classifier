"""Step 3: feature engineering (RR intervals, morphology, QRS width, wavelets).

Build the feature table for all training/test records:
    python features.py                 # all non-paced records -> data/features.csv
    python features.py 100 101         # only some records
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
import pywt
from scipy.ndimage import uniform_filter1d
from scipy.stats import kurtosis, skew

import config as cfg
from data import load_annotated_record, segment_beats, to_aami


# --------------------------------------------------------------------------
# RR-interval features (rhythm context)
# --------------------------------------------------------------------------
def rr_features(peaks: np.ndarray, fs: float, local_n: int = 10) -> pd.DataFrame:
    """One row per peak. Intervals are in seconds.

    The ratio features are the useful ones: a premature beat has a short previous RR
    and a long next RR (compensatory pause) relative to the patient's own rhythm.
    """
    peaks = np.asarray(peaks, dtype=int)
    if len(peaks) < 3:
        raise ValueError("Need at least 3 beats to compute RR features.")
    rr = np.diff(peaks) / fs
    prev_rr = np.r_[rr[0], rr]        # first beat has no previous RR, reuse the next one
    next_rr = np.r_[rr, rr[-1]]       # last beat has no next RR, reuse the previous one

    local = pd.Series(prev_rr).rolling(local_n, min_periods=1)
    local_avg = local.mean().to_numpy()
    local_std = local.std().fillna(0.0).to_numpy()
    patient_avg = rr.mean()           # uses no labels, only the record's own rhythm

    return pd.DataFrame({
        "rr_prev": prev_rr,
        "rr_next": next_rr,
        "rr_local_avg": local_avg,
        "rr_local_std": local_std,
        "rr_prev_local_ratio": prev_rr / local_avg,
        "rr_next_local_ratio": next_rr / local_avg,
        "rr_prev_patient_ratio": prev_rr / patient_avg,
        "rr_next_patient_ratio": next_rr / patient_avg,
        "rr_next_prev_ratio": next_rr / prev_rr,
        "rr_diff": next_rr - prev_rr,
    })


# --------------------------------------------------------------------------
# QRS width (simple slope-based heuristic)
# --------------------------------------------------------------------------
def qrs_width(beats: np.ndarray, pre: int, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Estimate QRS width (ms) and QRS area per beat.

    Onset/offset are where the smoothed absolute slope falls below 15% of the steepest
    slope near the R-peak. It is a heuristic, not a clinical delineation, but it is
    fast and separates wide ventricular beats from narrow normal ones reasonably well.
    """
    slope = np.abs(np.gradient(beats, axis=1))
    slope = uniform_filter1d(slope, size=max(1, int(0.008 * fs)), axis=1, mode="nearest")
    n, length = beats.shape
    win = int(0.06 * fs)              # where to look for the steepest slope
    lim = int(0.14 * fs)              # never search further than 140 ms from the peak
    quiet = max(2, int(0.01 * fs))    # samples of low slope that end the search
    width = np.zeros(n)
    area = np.zeros(n)

    for i in range(n):
        s = slope[i]
        thr = 0.15 * s[pre - win:pre + win + 1].max()
        if thr <= 0:
            continue
        above = s > thr
        left0 = pre - win + int(np.argmax(s[pre - win:pre + 1]))
        right0 = pre + int(np.argmax(s[pre:pre + win + 1]))

        onset, run = left0, 0
        for j in range(left0, max(pre - lim, 0), -1):
            if above[j]:
                onset, run = j, 0
            else:
                run += 1
                if run >= quiet:
                    break
        offset, run = right0, 0
        for j in range(right0, min(pre + lim, length - 1)):
            if above[j]:
                offset, run = j, 0
            else:
                run += 1
                if run >= quiet:
                    break
        width[i] = (offset - onset) / fs * 1000.0
        area[i] = np.abs(beats[i, onset:offset + 1]).sum() / fs
    return width, area


# --------------------------------------------------------------------------
# Morphology and statistics
# --------------------------------------------------------------------------
def morphology_features(beats: np.ndarray, fs: float) -> pd.DataFrame:
    """Amplitude, statistical and QRS features. `beats` must already be amplitude-normalised."""
    pre = int(round(cfg.BEAT_PRE_S * fs))
    guard_pre = int(0.08 * fs)        # stay clear of the QRS when looking for a P wave
    guard_post = int(0.12 * fs)       # stay clear of the QRS when looking for a T wave
    width, area = qrs_width(beats, pre, fs)

    return pd.DataFrame({
        "r_amp": beats[:, pre],
        "amp_max": beats.max(axis=1),
        "amp_min": beats.min(axis=1),
        "amp_ptp": np.ptp(beats, axis=1),
        "amp_mean": beats.mean(axis=1),
        "amp_std": beats.std(axis=1),
        "amp_skew": skew(beats, axis=1),
        "amp_kurt": kurtosis(beats, axis=1),
        "energy": (beats ** 2).mean(axis=1),
        "abs_area": np.abs(beats).sum(axis=1) / fs,
        "max_slope": np.abs(np.gradient(beats, axis=1)).max(axis=1) * fs,
        "pre_peak_abs": np.abs(beats[:, :max(1, pre - guard_pre)]).max(axis=1),   # P-wave region
        "post_peak_abs": np.abs(beats[:, pre + guard_post:]).max(axis=1),         # T-wave region
        "qrs_width_ms": width,
        "qrs_area": area,
    })


# --------------------------------------------------------------------------
# Wavelet features
# --------------------------------------------------------------------------
def wavelet_features(beats: np.ndarray, wavelet: str = "db4", level: int = 4) -> pd.DataFrame:
    """Approximation coefficients (coarse beat shape) plus energy/std/max per detail band."""
    coeffs = pywt.wavedec(beats, wavelet, level=level, axis=1)
    cols: dict[str, np.ndarray] = {}
    for k in range(coeffs[0].shape[1]):
        cols[f"wl_a{level}_{k}"] = coeffs[0][:, k]
    for lvl, d in zip(range(level, 0, -1), coeffs[1:]):
        cols[f"wl_d{lvl}_energy"] = (d ** 2).sum(axis=1)
        cols[f"wl_d{lvl}_std"] = d.std(axis=1)
        cols[f"wl_d{lvl}_maxabs"] = np.abs(d).max(axis=1)
    return pd.DataFrame(cols)


# --------------------------------------------------------------------------
# All features for one record
# --------------------------------------------------------------------------
def extract_features(x_filtered: np.ndarray, peaks: np.ndarray, fs: float) -> pd.DataFrame:
    """Feature matrix for every beat that has a full window.

    The returned index holds each row's position in `peaks`, so callers can look up
    labels or predictions with `labels[features.index]`. The "sample" column is the
    R-peak sample index.

    Amplitudes are divided by the record's median R-peak height. That removes most of the
    gain difference between recordings (and works for uploaded signals in unknown units).
    """
    peaks = np.asarray(peaks, dtype=int)
    scale = float(np.median(np.abs(x_filtered[peaks])))
    scale = scale if scale > 1e-8 else 1.0
    beats, idx = segment_beats(x_filtered / scale, peaks, fs)
    if len(idx) == 0:
        raise ValueError("No beats with a full window around them.")

    rr = rr_features(peaks, fs).iloc[idx].reset_index(drop=True)
    out = pd.concat([rr, morphology_features(beats, fs), wavelet_features(beats)], axis=1)
    out.insert(0, "sample", peaks[idx])
    out.index = idx
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


# --------------------------------------------------------------------------
# Build the CSV used for training
# --------------------------------------------------------------------------
def build_feature_table(records: list[str] | None = None) -> pd.DataFrame:
    records = records or [r for r in cfg.ALL_RECORDS if r not in cfg.PACED]
    frames = []
    for rec in records:
        t0 = time.time()
        try:
            xf, fs, peaks, symbols = load_annotated_record(rec)
            labels = to_aami(symbols)
            f = extract_features(xf, peaks, fs)
        except Exception as exc:  # keep going if one record is missing or broken
            print(f"  {rec}: skipped ({exc})")
            continue
        f.insert(0, "record", rec)
        f.insert(2, "symbol", symbols[f.index])
        f.insert(3, "label", labels[f.index])
        frames.append(f)
        print(f"  {rec}: {len(f):5d} beats  ({time.time() - t0:.1f}s)")

    if not frames:
        raise SystemExit("No records processed. Did you run download_data.py?")
    table = pd.concat(frames, ignore_index=True)
    cfg.FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(cfg.FEATURES_CSV, index=False)
    print(f"\nSaved {len(table)} beats x {table.shape[1]} columns to {cfg.FEATURES_CSV}")

    for name, recs in (("DS1 (train)", cfg.DS1), ("DS2 (test)", cfg.DS2)):
        counts = table[table["record"].isin(recs)]["label"].value_counts()
        print(f"{name:12s}", {c: int(counts.get(c, 0)) for c in cfg.CLASSES})
    print("Note how imbalanced this is. N dominates, S/F are rare and Q is almost absent.")
    return table


if __name__ == "__main__":
    build_feature_table(sys.argv[1:] or None)
