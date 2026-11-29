"""Step 1: download MIT-BIH Arrhythmia Database from PhysioNet with wfdb.

Usage:
    python download_data.py            # all 48 records (~100 MB)
    python download_data.py 100 101    # just a few records for a quick test
"""
from __future__ import annotations

import sys

import wfdb

import config as cfg


def is_complete(record: str) -> bool:
    """A record is usable if its header, signal and annotation files all exist."""
    return all((cfg.DATA_DIR / f"{record}.{ext}").exists() for ext in ("hea", "dat", "atr"))


def main(records: list[str] | None = None) -> None:
    records = records or cfg.ALL_RECORDS
    cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)

    missing = [r for r in records if not is_complete(r)]
    if not missing:
        print(f"All {len(records)} records already in {cfg.DATA_DIR}")
        return

    print(f"Downloading {len(missing)} record(s) to {cfg.DATA_DIR} ...")
    wfdb.dl_database("mitdb", dl_dir=str(cfg.DATA_DIR), records=missing)

    still_missing = [r for r in records if not is_complete(r)]
    if still_missing:
        print("Some records failed to download:", still_missing)
        print("Check your internet connection and run the script again.")
        sys.exit(1)
    print("Done.")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
