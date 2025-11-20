"""
Export utilities for simgen.

Functions:
- save_mem(int_array, path, bits=8, signed=True): Write one hex sample per line
  suitable for Verilog $readmemh. Values are clipped to the representable range
  and encoded as two's complement when signed=True.
- save_npy(array, path): Save array to .npy using numpy.save.
- save_csv(array, path): Save array to .csv using numpy.savetxt (comma-separated).

Notes:
- These helpers will create parent directories if they do not exist.
- For save_mem, the hex digit width is ceil(bits/4) with zero-padding.
"""

from __future__ import annotations

from pathlib import Path
import warnings
from typing import Iterable, Union

import numpy as np

ArrayLike = Union[np.ndarray, Iterable[int]]


def _ensure_dir(path: Union[str, Path]) -> Path:
    p = Path(path)
    if p.parent and not p.parent.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save_mem(int_array: ArrayLike, path: Union[str, Path], *, bits: int = 8, signed: bool = True) -> Path:
    """Save integer samples as hex lines for $readmemh.

    Args:
        int_array: Iterable or numpy array of integer samples.
        path: Output filepath (e.g., "tools/generated/example.mem").
        bits: Bit width of samples (e.g., 8, 12, 14, 16).
        signed: If True, interpret input as signed and encode as two's complement.

    Behavior:
        - Clips values to the representable range for given bits/signed.
        - Encodes negatives using two's complement when signed=True.
        - Writes lowercase hex without 0x prefix, one value per line, zero-padded
          to width ceil(bits/4).

    Returns:
        Path to the written file.
    """
    if bits <= 0:
        raise ValueError("bits must be positive")

    arr = np.asarray(int_array)
    if not np.issubdtype(arr.dtype, np.integer):
        # attempt to cast
        arr = arr.astype(np.int64, copy=False)

    # Determine range and mask
    if signed:
        min_val = -(1 << (bits - 1))
        max_val = (1 << (bits - 1)) - 1
    else:
        min_val = 0
        max_val = (1 << bits) - 1
    mask = (1 << bits) - 1

    # Clip to range with warning if clipping occurs
    clipped = arr
    if np.any(arr < min_val) or np.any(arr > max_val):
        warnings.warn(
            "Values clipped to representable range for the specified bits/signed",
            RuntimeWarning,
        )
        clipped = np.clip(arr, min_val, max_val)

    # Map to two's complement if signed, otherwise leave as-is
    if signed:
        # Ensure int64 then mask to bits for two's complement representation
        twos = (clipped.astype(np.int64) & mask).astype(np.uint64)
        out_vals = twos
    else:
        out_vals = clipped.astype(np.uint64)

    # Hex width and formatting
    hex_width = (bits + 3) // 4
    fmt = f"0{hex_width}x"

    p = _ensure_dir(path)
    with p.open("w", encoding="utf-8") as f:
        for v in out_vals:
            f.write(format(int(v), fmt) + "\n")
    return p


def save_npy(array: ArrayLike, path: Union[str, Path]) -> Path:
    """Save array to .npy (creates parent directories if needed)."""
    p = _ensure_dir(path)
    np.save(p, np.asarray(array))
    return Path(str(p) + ("" if str(p).endswith(".npy") else ".npy"))


def save_csv(array: ArrayLike, path: Union[str, Path]) -> Path:
    """Save array to .csv with comma separator (creates dirs if needed)."""
    p = _ensure_dir(path)
    arr = np.asarray(array)
    # 1D arrays -> single column; 2D arrays preserved
    np.savetxt(p, arr, delimiter=",", fmt="%d" if np.issubdtype(arr.dtype, np.integer) else "%.10g")
    return p


def save_mem_interleaved(
    ch1: ArrayLike,
    ch2: ArrayLike,
    path: Union[str, Path],
    *,
    bits: int = 8,
    signed: bool = True,
) -> Path:
    """Save interleaved CH1/CH2 samples to a single .mem file.

    Sequence: CH1[0], CH2[0], CH1[1], CH2[1], ...
    Lengths of ch1 and ch2 must match.
    """
    a1 = np.asarray(ch1)
    a2 = np.asarray(ch2)
    if a1.shape != a2.shape:
        raise ValueError("ch1/ch2 must have the same shape for interleaving")
    inter = np.empty(a1.size + a2.size, dtype=a1.dtype)
    inter[0::2] = a1.reshape(-1)
    inter[1::2] = a2.reshape(-1)
    return save_mem(inter, path, bits=bits, signed=signed)
