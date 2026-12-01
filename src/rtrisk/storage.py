"""Parquet storage: data/raw/<dataset>/date=<ET trading date>/<dataset>_<UTC ts>.parquet"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import DATA_DIR, ET


def write(df: pd.DataFrame | None, dataset: str, ts: datetime, tag: str | None = None) -> Path | None:
    if df is None or df.empty:
        return None
    folder = DATA_DIR / "raw" / dataset / f"date={ts.astimezone(ET):%Y-%m-%d}"
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{dataset}{'_' + tag if tag else ''}_{ts:%Y%m%dT%H%M%SZ}.parquet"
    path = folder / name
    df.to_parquet(path, index=False)
    return path


def read(dataset: str, date: str | None = None) -> pd.DataFrame:
    """Load every file of a dataset (optionally one ET date) into one frame."""
    base = DATA_DIR / "raw" / dataset
    pattern = f"date={date}/*.parquet" if date else "date=*/*.parquet"
    files = sorted(base.glob(pattern))
    if not files:
        return pd.DataFrame()
    return pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
