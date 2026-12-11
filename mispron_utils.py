"""Shared data loading, grouping and evaluation for the mispronunciation notebooks.

Dataset layout (``DataSet/``):
  * ``<n>.<word>/NNN.m4a``  - correctly pronounced clips, one folder per vocabulary word (100 words).
  * ``fold14/*.m4a``        - mispronounced clips. They carry no word label; file names are recording
                              timestamps (``AUDIO-YYYY-MM-DD-HH-MM-SS``) or ``New Recording NNNN``.

Labels: ``mispronounced = 1`` (positive class), ``correct = 0``. Note that the original 2024 notebook and
``annotation.py`` use the opposite coding (``fold14`` = 0).

Why a grouped split: a random clip-level split can put near-identical recordings (same session, same speaker,
exact duplicates) on both sides of the split. ``StratifiedGroupKFold`` keeps every group on one side:
  * correct clips are grouped by clip number ``NNN`` (assumed to be the same speaker/session across words),
  * mispronounced clips are grouped by recording session (date + hour, or a block of 10 ``New Recording``
    numbers).
Exact duplicate files (same SHA-1) are dropped before splitting.
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import av
import librosa
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

INCORRECT_DIR = "fold14"
SEED = 42


def data_dir() -> Path:
    """Audio root: ``$MISPRON_DATA_DIR`` if set, else ``DataSet/`` next to this file."""
    return Path(os.environ.get("MISPRON_DATA_DIR", Path(__file__).with_name("DataSet")))


def _group(folder: str, name: str) -> str:
    if folder != INCORRECT_DIR:
        return "correct-clip-" + Path(name).stem.split()[0]
    m = re.match(r"AUDIO-(\d{4}-\d{2}-\d{2})-(\d{2})", name)
    if m:
        return f"incorrect-session-{m.group(1)}-{m.group(2)}h"
    m = re.match(r"New Recording (\d+)", name)
    if m:
        return f"incorrect-newrec-{int(m.group(1)) // 10}"
    return "incorrect-other"


def build_manifest(root: Path | None = None) -> pd.DataFrame:
    """One row per clip: relative path, word, label, group, sha1, duplicate flag."""
    root = Path(root or data_dir())
    rows = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(folder.glob("*.m4a")):
            rows.append({
                "path": f"{folder.name}/{f.name}",
                "word": None if folder.name == INCORRECT_DIR else folder.name.split(".", 1)[1].strip(),
                "label": int(folder.name == INCORRECT_DIR),
                "group": _group(folder.name, f.name),
                "sha1": hashlib.sha1(f.read_bytes()).hexdigest(),
            })
    df = pd.DataFrame(rows)
    df["duplicate"] = df.duplicated("sha1", keep="first")
    df["readable"] = [_readable(root / p) for p in df.path]
    return df


def _readable(path: Path) -> bool:
    try:
        with av.open(str(path)) as c:
            return len(c.streams.audio) > 0
    except av.error.FFmpegError:
        return False


def load_audio(path: Path | str, sr: int) -> np.ndarray:
    """Decode any ffmpeg-readable file (m4a/AAC included) to mono float32 at ``sr`` Hz, via PyAV."""
    resampler = av.AudioResampler(format="flt", layout="mono", rate=sr)
    chunks = []
    with av.open(str(path)) as container:
        for frame in container.decode(audio=0):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)


def recording_info(path: Path | str) -> dict:
    """Container/codec facts that could leak the label (a 'shortcut' check, not a feature for the model)."""
    with av.open(str(path)) as c:
        s = c.streams.audio[0]
        return {"sample_rate": s.rate, "channels": s.channels, "bit_rate": s.bit_rate or 0,
                "duration_s": float(c.duration or 0) / 1e6}


def mfcc_mean(y: np.ndarray, sr: int = 22050, n_mfcc: int = 50) -> np.ndarray:
    """The original feature: 50 MFCCs averaged over time."""
    return np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc).T, axis=0)


def random_split(df: pd.DataFrame, test_size: float = 0.2):
    """The original evaluation: one random 80/20 split by clip (random_state=42)."""
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=test_size, random_state=SEED)
    return [(tr, te)]


def grouped_folds(df: pd.DataFrame, n_splits: int = 5):
    """Stratified, group-disjoint folds (no group appears in both train and test)."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    return list(cv.split(np.zeros(len(df)), df["label"].values, df["group"].values))


def class_weights(y: np.ndarray) -> dict:
    n, pos = len(y), int(y.sum())
    return {0: n / (2 * (n - pos)), 1: n / (2 * pos)}


def scores(y_true: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    """Metrics for the mispronounced (positive) class, plus accuracy and the majority baseline."""
    y_hat = (p >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_hat),
        "majority_baseline": max(y_true.mean(), 1 - y_true.mean()),
        "precision_mis": precision_score(y_true, y_hat, zero_division=0),
        "recall_mis": recall_score(y_true, y_hat, zero_division=0),
        "f1_mis": f1_score(y_true, y_hat, zero_division=0),
        "pr_auc_mis": average_precision_score(y_true, p),
        "roc_auc": roc_auc_score(y_true, p),
        "n_test": len(y_true),
        "n_mis_test": int(y_true.sum()),
    }


def summarize(rows: list[dict]) -> pd.DataFrame:
    """Per-fold table plus mean and std rows."""
    t = pd.DataFrame(rows)
    num = t.select_dtypes("number")
    return pd.concat([t, num.mean().to_frame("mean").T, num.std().to_frame("std").T])
