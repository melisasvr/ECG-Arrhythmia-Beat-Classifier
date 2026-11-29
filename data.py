"""Step 2 + 4: loading records, preprocessing, R-peak detection, beat segmentation,
AAMI label mapping and the inter-patient DS1/DS2 split.

Quick sanity check on one record:
    python data.py 100
"""
from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path

import neurokit2 as nk
import numpy as np
import pandas as pd
import wfdb
from scipy.ndimage import median_filter
from scipy.signal import butter, resample_poly, sosfiltfilt

import config as cfg

META_COLS = ["record", "sample", "symbol", "label"]


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def available_records(data_dir: Path = cfg.DATA_DIR) -> list[str]:
    """Record names that have a header file in data_dir."""
    d = Path(data_dir)
    return sorted(p.stem for p in d.glob("*.hea")) if d.exists() else []


def read_record(name: str, data_dir: Path = cfg.DATA_DIR) -> tuple[np.ndarray, int, str]:
    """Return (signal, fs, lead_name). Uses MLII when present, else the first channel.

    Some records (102, 104, 114...) list the leads in a different order, so we look
    the lead up by name instead of assuming channel 0.
    """
    rec = wfdb.rdrecord(str(Path(data_dir) / name))
    names = [s.upper() for s in rec.sig_name]
    idx = names.index("MLII") if "MLII" in names else 0
    x = np.asarray(rec.p_signal[:, idx], dtype=float)
    return x, int(rec.fs), rec.sig_name[idx]


def read_annotations(name: str, data_dir: Path = cfg.DATA_DIR) -> tuple[np.ndarray, np.ndarray]:
    """Return (sample_indices, symbols) for real beats only (rhythm/comment marks are dropped)."""
    ann = wfdb.rdann(str(Path(data_dir) / name), "atr")
    symbols = np.array(ann.symbol)
    keep = np.isin(symbols, list(cfg.AAMI_MAP))
    return np.asarray(ann.sample)[keep], symbols[keep]


def to_aami(symbols: np.ndarray) -> np.ndarray:
    """Map MIT-BIH annotation symbols to AAMI classes (N, S, V, F, Q)."""
    return np.array([cfg.AAMI_MAP[s] for s in symbols])


def resample_to(x: np.ndarray, fs: float, target: int = cfg.FS) -> np.ndarray:
    """Resample to the model's sampling rate so beat windows have the same length."""
    if int(round(fs)) == target:
        return x
    frac = Fraction(target, int(round(fs))).limit_denominator(1000)
    return resample_poly(x, frac.numerator, frac.denominator)


# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------
def remove_baseline(x: np.ndarray, fs: float) -> np.ndarray:
    """Classic two-stage median filter (200 ms then 600 ms) estimates the baseline."""
    k1 = int(0.2 * fs) // 2 * 2 + 1   # odd kernel sizes
    k2 = int(0.6 * fs) // 2 * 2 + 1
    base = median_filter(x, size=k1, mode="nearest")
    base = median_filter(base, size=k2, mode="nearest")
    return x - base


def bandpass(x: np.ndarray, fs: float, low: float = 0.5, high: float = 40.0) -> np.ndarray:
    """Zero-phase Butterworth band-pass (order 4, applied forward and backward)."""
    high = min(high, 0.9 * fs / 2)
    sos = butter(4, [low, high], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def preprocess(x: np.ndarray, fs: float) -> np.ndarray:
    """Baseline removal then 0.5-40 Hz band-pass."""
    x = np.nan_to_num(np.asarray(x, dtype=float))
    if len(x) < 3 * fs:
        raise ValueError("Signal is too short (need at least 3 seconds).")
    x = x - np.median(x)
    return bandpass(remove_baseline(x, fs), fs, *cfg.BANDPASS_HZ)


# --------------------------------------------------------------------------
# R-peaks and beat segmentation
# --------------------------------------------------------------------------
def detect_rpeaks(x_filtered: np.ndarray, fs: float, method: str = "neurokit") -> np.ndarray:
    """R-peak detection with neurokit2. Returns sample indices."""
    _, info = nk.ecg_peaks(x_filtered, sampling_rate=int(fs), method=method)
    return np.asarray(info["ECG_R_Peaks"], dtype=int)


def refine_peaks(x: np.ndarray, peaks: np.ndarray, fs: float, window_s: float = 0.05) -> np.ndarray:
    """Snap each peak to the largest absolute deflection within +/- window_s.

    MIT-BIH annotations can sit a few samples away from the true apex, and detectors
    differ too. Using the same snapping for both keeps training and app consistent.
    """
    w = int(window_s * fs)
    out = []
    for p in np.asarray(peaks, dtype=int):
        lo, hi = max(0, p - w), min(len(x), p + w + 1)
        if hi - lo < 3:
            out.append(p)
            continue
        seg = x[lo:hi]
        out.append(lo + int(np.argmax(np.abs(seg - np.median(seg)))))
    return np.asarray(out, dtype=int)


def segment_beats(x: np.ndarray, peaks: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Cut a fixed window around every R-peak.

    Returns (beats, idx): beats has shape (n_valid, window_len) and idx holds the
    positions in `peaks` that had a full window (beats near the edges are skipped).
    """
    pre = int(round(cfg.BEAT_PRE_S * fs))
    post = int(round(cfg.BEAT_POST_S * fs))
    peaks = np.asarray(peaks, dtype=int)
    idx = np.flatnonzero((peaks - pre >= 0) & (peaks + post <= len(x)))
    if len(idx) == 0:
        return np.empty((0, pre + post)), idx
    return np.stack([x[p - pre:p + post] for p in peaks[idx]]), idx


def load_annotated_record(name: str, data_dir: Path = cfg.DATA_DIR):
    """Filtered signal + annotated beat positions + their symbols (used for training)."""
    x, fs, _ = read_record(name, data_dir)
    xf = preprocess(x, fs)
    samples, symbols = read_annotations(name, data_dir)
    peaks = refine_peaks(xf, samples, fs)
    # Snapping can (rarely) land two annotations on the same sample. Keep the first.
    peaks, first = np.unique(peaks, return_index=True)
    return xf, fs, peaks, symbols[first]


def peak_detection_scores(det: np.ndarray, ref: np.ndarray, fs: float, tol_s: float = 0.075):
    """Rough sensitivity / PPV of detected peaks against reference peaks."""
    det = np.sort(np.asarray(det))
    if len(det) == 0 or len(ref) == 0:
        return 0.0, 0.0
    tol = int(tol_s * fs)
    pos = np.searchsorted(det, ref)
    left = det[np.clip(pos - 1, 0, len(det) - 1)]
    right = det[np.clip(pos, 0, len(det) - 1)]
    near = np.minimum(np.abs(ref - left), np.abs(ref - right))
    tp = int((near <= tol).sum())
    return tp / len(ref), tp / len(det)


# --------------------------------------------------------------------------
# Features table I/O and the inter-patient split
# --------------------------------------------------------------------------
def load_features(path: Path = cfg.FEATURES_CSV) -> pd.DataFrame:
    # record must stay a string ("100", not 100) so it matches the DS1/DS2 lists
    return pd.read_csv(path, dtype={"record": str})


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META_COLS]


def split_ds1_ds2(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Inter-patient split. DS1 trains (and is tuned with grouped CV), DS2 is the test set.

    PITFALL: a random beat-level split puts beats of the same patient in both train and
    test. Models then memorise patient-specific morphology and the scores look great
    but do not hold up on new patients. Always split by record.
    """
    train = df[df["record"].isin(cfg.DS1)].reset_index(drop=True)
    test = df[df["record"].isin(cfg.DS2)].reset_index(drop=True)
    overlap = set(train["record"]) & set(test["record"])
    assert not overlap, f"Patient leakage between DS1 and DS2: {overlap}"
    return train, test


# --------------------------------------------------------------------------
# Command line sanity check
# --------------------------------------------------------------------------
if __name__ == "__main__":
    rec = sys.argv[1] if len(sys.argv) > 1 else "100"
    xf, fs, peaks, syms = load_annotated_record(rec)
    labels = to_aami(syms)
    print(f"Record {rec}: fs={fs} Hz, {len(xf) / fs / 60:.1f} min, {len(peaks)} annotated beats")
    vals, cnts = np.unique(labels, return_counts=True)
    print("AAMI counts:", {str(v): int(c) for v, c in zip(vals, cnts)})

    det = refine_peaks(xf, detect_rpeaks(xf, fs), fs)
    sens, ppv = peak_detection_scores(det, peaks, fs)
    print(f"neurokit2 detector vs annotations: sensitivity={sens:.3f}, PPV={ppv:.3f}")
