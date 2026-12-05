"""Real bit-exact 32-bit integer Arithmetic Coder powered by EP-BitNet.

Compresses raw bytes using causal probability predictions from any trained EP-BitNet
model, verifies 100% bit-exact lossless reconstruction (decoded == original), and
benchmarks actual compressed size against gzip (zlib), bzip2, and lzma (xz).
"""

from __future__ import annotations

import argparse
import bz2
import lzma
import sys
import time
import zlib
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import EPBitNetModel, ModelConfig
from src.prior import GPUByteNgramPrior

STATE_BITS = 32
FULL_RANGE = 1 << STATE_BITS
HALF = 1 << (STATE_BITS - 1)
QUARTER = 1 << (STATE_BITS - 2)
THREE_QUARTERS = 3 * QUARTER
MASK = FULL_RANGE - 1
TOTAL_FREQ = 1 << 16  # 65536


def probs_to_cdf(probs: np.ndarray) -> np.ndarray:
    """Convert 256-dim probability vector into strictly positive integer CDF summing to TOTAL_FREQ."""
    probs = np.asarray(probs, dtype=np.float64)
    probs = np.maximum(probs, 0.0)
    s = probs.sum()
    probs = probs / s if s > 0 else np.full(256, 1.0 / 256.0, dtype=np.float64)

    freqs = np.floor(probs * (TOTAL_FREQ - 256)).astype(np.int64) + 1
    diff = TOTAL_FREQ - int(freqs.sum())
    if diff > 0:
        freqs[int(np.argmax(probs))] += diff
    elif diff < 0:
        rem = -diff
        for idx in np.argsort(-freqs):
            take = min(rem, int(freqs[idx]) - 1)
            freqs[idx] -= take
            rem -= take
            if rem == 0:
                break

    cdf = np.zeros(257, dtype=np.int64)
    cdf[1:] = np.cumsum(freqs)
    return cdf


class ArithmeticEncoder:
    """Standard 32-bit integer arithmetic encoder emitting raw bits."""

    def __init__(self) -> None:
        self.low = 0
        self.high = MASK
        self.underflow = 0
        self.bits: List[int] = []

    def _emit(self, bit: int) -> None:
        self.bits.append(bit)
        inv = 1 - bit
        if self.underflow > 0:
            self.bits.extend([inv] * self.underflow)
            self.underflow = 0

    def encode_symbol(self, cdf: np.ndarray, sym: int) -> None:
        rng = self.high - self.low + 1
        self.high = self.low + (rng * int(cdf[sym + 1])) // TOTAL_FREQ - 1
        self.low = self.low + (rng * int(cdf[sym])) // TOTAL_FREQ

        while True:
            if self.high < HALF:
                self._emit(0)
            elif self.low >= HALF:
                self._emit(1)
                self.low -= HALF
                self.high -= HALF
            elif self.low >= QUARTER and self.high < THREE_QUARTERS:
                self.underflow += 1
                self.low -= QUARTER
                self.high -= QUARTER
            else:
                break
            self.low = (self.low << 1) & MASK
            self.high = ((self.high << 1) | 1) & MASK

    def finish(self) -> bytes:
        self.underflow += 1
        self._emit(0 if self.low < QUARTER else 1)
        # Pack bits into bytes
        pad = (8 - (len(self.bits) % 8)) % 8
        bits = self.bits + [0] * pad
        out = bytearray(len(bits) // 8)
        for i in range(0, len(bits), 8):
            b = 0
            for j in range(8):
                b = (b << 1) | bits[i + j]
            out[i // 8] = b
        return bytes(out)


class ArithmeticDecoder:
    """Matching 32-bit integer arithmetic decoder."""

    def __init__(self, payload: bytes) -> None:
        self.bits: List[int] = []
        for byte in payload:
            for shift in range(7, -1, -1):
                self.bits.append((byte >> shift) & 1)
        self.pos = 0
        self.low = 0
        self.high = MASK
        self.code = 0
        for _ in range(STATE_BITS):
            self.code = (self.code << 1) | self._read_bit()

    def _read_bit(self) -> int:
        if self.pos < len(self.bits):
            b = self.bits[self.pos]
            self.pos += 1
            return b
        return 0

    def decode_symbol(self, cdf: np.ndarray) -> int:
        rng = self.high - self.low + 1
        scaled = ((self.code - self.low + 1) * TOTAL_FREQ - 1) // rng
        # Binary search in cdf[0..256] such that cdf[sym] <= scaled < cdf[sym + 1]
        sym = int(np.searchsorted(cdf, scaled, side="right")) - 1
        sym = max(0, min(255, sym))

        self.high = self.low + (rng * int(cdf[sym + 1])) // TOTAL_FREQ - 1
        self.low = self.low + (rng * int(cdf[sym])) // TOTAL_FREQ

        while True:
            if self.high < HALF:
                pass
            elif self.low >= HALF:
                self.low -= HALF
                self.high -= HALF
                self.code -= HALF
            elif self.low >= QUARTER and self.high < THREE_QUARTERS:
                self.low -= QUARTER
                self.high -= QUARTER
                self.code -= QUARTER
            else:
                break
            self.low = (self.low << 1) & MASK
            self.high = ((self.high << 1) | 1) & MASK
            self.code = ((self.code << 1) | self._read_bit()) & MASK
        return sym


@torch.no_grad()
def _predict_next_probs(
    model: EPBitNetModel,
    prior: Optional[GPUByteNgramPrior],
    prefix: List[int],
    device: torch.device,
    ctx_window: int,
) -> np.ndarray:
    """Strictly deterministic FP32 causal prediction of next byte given prefix."""
    if len(prefix) == 0:
        if prior is not None:
            return torch.exp(prior.all_logp[0].float()).cpu().numpy()
        return np.full(256, 1.0 / 256.0, dtype=np.float64)
    window = prefix[-ctx_window:]
    x = torch.tensor([window], dtype=torch.long, device=device)
    logits, _ = model(x, prior=prior if model.needs_prior() else None)
    probs = F.softmax(logits[0, -1, :].float(), dim=-1)
    return probs.cpu().numpy()


@torch.no_grad()
def compress_and_verify_lossless(
    model: EPBitNetModel,
    prior: Optional[GPUByteNgramPrior],
    raw_bytes: bytes,
    device: torch.device,
    ctx_window: int = 256,
) -> dict:
    """Bit-exact lossless compress -> decompress verification + standard codec comparison."""
    model.eval()
    data = list(raw_bytes)
    n = len(data)

    t0 = time.perf_counter()
    enc = ArithmeticEncoder()
    prefix: List[int] = []
    for sym in data:
        probs = _predict_next_probs(model, prior, prefix, device, ctx_window)
        enc.encode_symbol(probs_to_cdf(probs), sym)
        prefix.append(sym)
    compressed = enc.finish()
    t_enc = time.perf_counter() - t0

    t1 = time.perf_counter()
    dec = ArithmeticDecoder(compressed)
    reconstructed: List[int] = []
    for _ in range(n):
        probs = _predict_next_probs(model, prior, reconstructed, device, ctx_window)
        sym = dec.decode_symbol(probs_to_cdf(probs))
        reconstructed.append(sym)
    t_dec = time.perf_counter() - t1

    decoded_bytes = bytes(reconstructed)
    exact_match = (decoded_bytes == raw_bytes)
    assert exact_match, "LOSSLESS VERIFICATION FAILED: decoded bytes differ from original!"

    zlib_sz = len(zlib.compress(raw_bytes, level=9))
    bz2_sz = len(bz2.compress(raw_bytes, compresslevel=9))
    lzma_sz = len(lzma.compress(raw_bytes, preset=9))

    return {
        "raw_bytes": n,
        "exact_lossless": exact_match,
        "ep_bitnet_bytes": len(compressed),
        "ep_bitnet_bpb": round(len(compressed) * 8.0 / max(n, 1), 4),
        "zlib_bytes": zlib_sz,
        "zlib_bpb": round(zlib_sz * 8.0 / max(n, 1), 4),
        "bz2_bytes": bz2_sz,
        "bz2_bpb": round(bz2_sz * 8.0 / max(n, 1), 4),
        "lzma_bytes": lzma_sz,
        "lzma_bpb": round(lzma_sz * 8.0 / max(n, 1), 4),
        "encode_time_s": round(t_enc, 2),
        "decode_time_s": round(t_dec, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Bit-exact lossless compression benchmark using EP-BitNet")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to *_best.pt checkpoint.")
    parser.add_argument("--prior", type=str, default=None, help="Path to cached prior_*_full.pt.")
    parser.add_argument("--input-file", type=str, required=True, help="Raw file (e.g. data/enwik8).")
    parser.add_argument("--offset", type=int, default=95_000_000, help="Byte offset into input file (95M = enwik8 test).")
    parser.add_argument("--num-bytes", type=int, default=1024, help="Number of bytes to compress & bit-verify.")
    parser.add_argument("--ctx-window", type=int, default=256, help="Causal context window.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["model_cfg"])
    model = EPBitNetModel(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    prior = GPUByteNgramPrior.load(args.prior, map_location=device).to(device) if args.prior else None

    with open(args.input_file, "rb") as f:
        f.seek(args.offset)
        raw = f.read(args.num_bytes)

    res = compress_and_verify_lossless(model, prior, raw, device=device, ctx_window=args.ctx_window)
    print("\n=== Bit-Exact Lossless Compression Benchmark ===")
    print(f"Model      : {cfg.name} (exact_lossless={res['exact_lossless']})")
    print(f"Raw size   : {res['raw_bytes']} bytes (8.0000 BPB)")
    print(f"EP-BitNet  : {res['ep_bitnet_bytes']:5d} bytes ({res['ep_bitnet_bpb']:.4f} BPB) [enc={res['encode_time_s']}s, dec={res['decode_time_s']}s]")
    print(f"gzip (lv9) : {res['zlib_bytes']:5d} bytes ({res['zlib_bpb']:.4f} BPB)")
    print(f"bzip2(lv9) : {res['bz2_bytes']:5d} bytes ({res['bz2_bpb']:.4f} BPB)")
    print(f"lzma (lv9) : {res['lzma_bytes']:5d} bytes ({res['lzma_bpb']:.4f} BPB)")


if __name__ == "__main__":
    main()
