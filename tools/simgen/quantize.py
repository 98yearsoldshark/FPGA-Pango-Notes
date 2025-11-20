"""
量化与 ADC 映射（A最小实现，兼容两种形态）

提供：
- quantize(x, bits=8, signed=True): 将相对FS浮点[-1,1]量化为整型码（四舍五入+饱和）。
- map_to_adc(x, cfg_or_bits=8, signed=True):
  * 若传入 dict：从 cfg 读取 {bits, signed, gain=1.0, offset=0.0} 并执行增益/偏置后量化；
  * 若传入 int：等价于 quantize(x, bits=cfg_or_bits, signed=signed)。

约定：
- 相对 FS：峰值 1.0 为 0 dBFS；signed=True 使用 [-2^(b-1), 2^(b-1)-1]，unsigned 用 [0,2^b-1]。
"""

from __future__ import annotations

import numpy as np

from typing import Dict, Union

__all__ = ["map_to_adc", "quantize"]


def _choose_dtype(bits: int, signed: bool):
    if bits <= 8:
        return np.int8 if signed else np.uint8
    if bits <= 16:
        return np.int16 if signed else np.uint16
    return np.int32 if signed else np.uint32


def map_to_adc(x: np.ndarray, cfg_or_bits: Union[int, Dict] = 8, signed: bool = True) -> np.ndarray:
    """增益/偏置+量化：支持 dict 或 (bits,signed) 形态。

    - dict 形态：cfg = {bits, signed, gain=1.0, offset=0.0}
    - int  形态：等价于 quantize(x, bits=cfg_or_bits, signed=signed)
    """
    x = np.asarray(x, dtype=np.float64)

    if isinstance(cfg_or_bits, dict):
        bits = int(cfg_or_bits.get("bits", 8))
        signed = bool(cfg_or_bits.get("signed", True))
        gain = float(cfg_or_bits.get("gain", 1.0))
        offset = float(cfg_or_bits.get("offset", 0.0))
        x = x * gain + offset
    else:
        bits = int(cfg_or_bits)

    if signed:
        q_max = (1 << (bits - 1)) - 1
        q_min = - (1 << (bits - 1))
        y = np.rint(x * q_max)
        y = np.clip(y, q_min, q_max)
    else:
        q_max = (1 << bits) - 1
        y = np.rint((x + 1.0) * 0.5 * q_max)
        y = np.clip(y, 0, q_max)

    return y.astype(_choose_dtype(bits, signed), copy=False)


def quantize(x: np.ndarray, bits: int = 8, signed: bool = True) -> np.ndarray:
    """直接量化（不含增益/偏置）。"""
    return map_to_adc(x, bits, signed)
