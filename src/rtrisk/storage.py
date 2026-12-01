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


def latest_tagged(dataset: str, tag: str) -> Path | None:
    """Most recent raw file of a dataset with this tag (e.g. option_quotes, 'SPX_20261125')."""
    files = sorted((DATA_DIR / "raw" / dataset).glob(f"date=*/{dataset}_{tag}_*.parquet"))
    return files[-1] if files else None


def write_derived(df: pd.DataFrame, name: str, key: str) -> Path:
    """Derived (recomputable) outputs: data/derived/<name>/<name>_<key>.parquet, overwritten."""
    folder = DATA_DIR / "derived" / name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}_{key}.parquet"
    df.to_parquet(path, index=False)
    return path


def read_derived(name: str, key: str | None = None) -> pd.DataFrame:
    files = sorted((DATA_DIR / "derived" / name).glob(f"{name}_{key or '*'}.parquet"))
    if not files:
        return pd.DataFrame()
    return pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
