"""Dataset downloading, splitting, and byte-level batching for enwik8."""

from __future__ import annotations

import os
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import torch


ENWIK8_URLS = [
    "http://mattmahoney.net/dc/enwik8.zip",
    "https://data.deepai.org/enwik8.zip",
]


def download_enwik8(data_dir: str | Path) -> Path:
    """Download and extract enwik8 (100 MB raw Wikipedia XML bytes)."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_path = data_dir / "enwik8"
    if raw_path.exists() and raw_path.stat().st_size == 100_000_000:
        return raw_path

    zip_path = data_dir / "enwik8.zip"
    if not zip_path.exists() or zip_path.stat().st_size < 30_000_000:
        last_err: Exception | None = None
        for url in ENWIK8_URLS:
            try:
                print(f"[data] Downloading enwik8 from {url} ...")
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "Mozilla/5.0 (EP-BitNet Research)"},
                )
                with urllib.request.urlopen(req, timeout=120) as resp, open(
                    zip_path, "wb"
                ) as out:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        out.write(chunk)
                if zip_path.stat().st_size > 30_000_000:
                    break
            except Exception as exc:  # pragma: no cover
                last_err = exc
                print(f"[data] Failed {url}: {exc}")
        if not zip_path.exists() or zip_path.stat().st_size < 30_000_000:
            raise RuntimeError(f"Could not download enwik8.zip: {last_err}")

    print(f"[data] Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extract("enwik8", path=data_dir)
    assert raw_path.exists(), "enwik8 missing after extraction"
    return raw_path


@dataclass
class ByteSplits:
    """Byte-level train/val/test splits with disjoint 2-fold training halves for OOF prior."""

    train: np.ndarray  # uint8, shape (N_train,)
    val: np.ndarray    # uint8, shape (N_val,)
    test: np.ndarray   # uint8, shape (N_test,)
    fold_split_idx: int  # train[:fold_split_idx] = Fold A, train[fold_split_idx:] = Fold B


def load_enwik8_splits(
    data_dir: str | Path,
    train_bytes: int = 16_000_000,
    val_bytes: int = 1_000_000,
    test_bytes: int = 1_000_000,
) -> ByteSplits:
    """Load enwik8 splits.

    Standard enwik8 test/val sits at the end (90M-95M val, 95M-100M test).
    We take:
      - train: raw[:train_bytes] (capped at 90M)
      - val:   raw[90_000_000 : 90_000_000 + val_bytes]
      - test:  raw[95_000_000 : 95_000_000 + test_bytes]
    This keeps val/test strictly standard and disjoint regardless of train_bytes.
    """
    raw_path = download_enwik8(data_dir)
    raw = np.fromfile(raw_path, dtype=np.uint8)
    assert len(raw) == 100_000_000, f"Unexpected enwik8 size: {len(raw)}"

    train_bytes = min(train_bytes, 90_000_000)
    val_bytes = min(val_bytes, 5_000_000)
    test_bytes = min(test_bytes, 5_000_000)

    train = np.array(raw[:train_bytes], copy=True)
    val = np.array(raw[90_000_000 : 90_000_000 + val_bytes], copy=True)
    test = np.array(raw[95_000_000 : 95_000_000 + test_bytes], copy=True)
    fold_split_idx = len(train) // 2
    return ByteSplits(train=train, val=val, test=test, fold_split_idx=fold_split_idx)


def sample_train_batch(
    data: np.ndarray,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
    start_offset: int = 0,
    end_offset: int | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample a random causal batch (x, y) within data[start_offset:end_offset].

    Returns:
        x: int64 tensor of shape (B, T)
        y: int64 tensor of shape (B, T) shifted by +1 byte
    """
    if end_offset is None:
        end_offset = len(data)
    max_start = end_offset - seq_len - 1
    assert max_start > start_offset, "Segment too small for seq_len"
    starts = rng.integers(start_offset, max_start, size=batch_size)
    offsets = np.arange(seq_len + 1)[None, :]
    seqs = data[starts[:, None] + offsets]  # (B, T+1) uint8
    t = torch.from_numpy(seqs.astype(np.int64)).to(device, non_blocking=True)
    return t[:, :-1], t[:, 1:]


def iter_eval_batches(
    data: np.ndarray,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    max_batches: int | None = None,
):
    """Iterate deterministically over non-overlapping contiguous chunks for evaluation."""
    n_seqs = (len(data) - 1) // seq_len
    n_batches = n_seqs // batch_size
    if max_batches is not None:
        n_batches = min(n_batches, max_batches)
    for b_idx in range(n_batches):
        base = b_idx * batch_size * seq_len
        starts = base + np.arange(batch_size) * seq_len
        offsets = np.arange(seq_len + 1)[None, :]
        seqs = data[starts[:, None] + offsets]
        t = torch.from_numpy(seqs.astype(np.int64)).to(device, non_blocking=True)
        yield t[:, :-1], t[:, 1:]
