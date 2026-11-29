"""Central settings: paths, DS1/DS2 split, AAMI mapping, filter and window params."""
from __future__ import annotations

from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "mitdb"
FEATURES_CSV = ROOT / "data" / "features.csv"
ARTIFACTS_DIR = ROOT / "artifacts"

# ---- Signal settings -------------------------------------------------------
FS = 360                      # MIT-BIH sampling rate (Hz). The app resamples to this.
BANDPASS_HZ = (0.5, 40.0)     # band-pass corner frequencies
BEAT_PRE_S = 0.25             # seconds kept before the R-peak
BEAT_POST_S = 0.40            # seconds kept after the R-peak

# ---- Records ---------------------------------------------------------------
ALL_RECORDS = [
    "100", "101", "102", "103", "104", "105", "106", "107", "108", "109",
    "111", "112", "113", "114", "115", "116", "117", "118", "119",
    "121", "122", "123", "124",
    "200", "201", "202", "203", "205", "207", "208", "209", "210",
    "212", "213", "214", "215", "217", "219",
    "220", "221", "222", "223", "228", "230", "231", "232", "233", "234",
]

# Records with paced beats are left out, as in de Chazal et al. (2004).
PACED = ["102", "104", "107", "217"]

# Inter-patient split (de Chazal). 22 records each. No patient appears in both.
DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
       "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
       "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234"]

# ---- AAMI classes ----------------------------------------------------------
AAMI_MAP = {
    # N: normal and bundle branch block beats
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    # S: supraventricular ectopic
    "A": "S", "a": "S", "J": "S", "S": "S",
    # V: ventricular ectopic
    "V": "V", "E": "V",
    # F: fusion of ventricular and normal
    "F": "F",
    # Q: paced / unclassifiable
    "/": "Q", "f": "Q", "Q": "Q",
}
CLASSES = ["N", "S", "V", "F", "Q"]
CORE_CLASSES = ["N", "S", "V", "F"]   # Q has only ~15 beats in DS1+DS2, so it is reported separately
CLASS_NAMES = {
    "N": "Normal",
    "S": "Supraventricular ectopic",
    "V": "Ventricular ectopic",
    "F": "Fusion",
    "Q": "Unknown / paced",
}
CLASS_COLORS = {
    "N": "#2ca02c",
    "S": "#ff7f0e",
    "V": "#d62728",
    "F": "#9467bd",
    "Q": "#7f7f7f",
}
