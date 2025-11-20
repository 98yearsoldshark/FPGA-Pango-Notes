"""
I/O interfaces for simgen：WAV/CSV 导入与重采样（最小实现）。

提供：
- read_wav(path) -> dict：读取 WAV（1/2 通道、PCM/float），归一化到相对FS（[-1,1]），返回 {samples[N,C], fs}。
- read_csv(path, fs=None) -> dict：读取 CSV（[t, ch1[,ch2]] 或 [ch1[,ch2]]），自动分隔/表头，返回 {samples[N,C], fs?}。
- resample_to(samples, fs_src, fs_dst, n_dst=None) -> (samples2, fs_dst)：重采样（优先 scipy.signal.resample_poly，回退到线性插值）。

说明：
- 本模块尽量无强依赖：若 soundfile / scipy 不可用将自动回退。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple

import io as _io
import csv as _csv
import math

import numpy as np

_HAVE_SF = False
_HAVE_SCIPY = False
try:  # soundfile 优先（更通用）
    import soundfile as _sf  # type: ignore

    _HAVE_SF = True
except Exception:  # pragma: no cover
    _HAVE_SF = False

try:
    from scipy.io import wavfile as _scipy_wav  # type: ignore
    from scipy import signal as _scipy_signal  # type: ignore

    _HAVE_SCIPY = True
except Exception:  # pragma: no cover
    _HAVE_SCIPY = False


def read_wav(path: str | Path) -> dict:
    """读取 WAV 文件，输出相对FS归一化样本。

    Returns: {"samples": np.ndarray(N,C), "fs": float}
    - 若文件超过2通道，仅取前2通道。
    - PCM类型按位宽除以最大值归一化；浮点直接剪裁到[-1,1]。
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)

    if _HAVE_SF:
        data, fs = _sf.read(str(p), always_2d=True)
        arr = np.asarray(data)
        # soundfile 已返回float，保证范围
        arr = np.clip(arr, -1.0, 1.0)
    elif _HAVE_SCIPY:
        fs, data = _scipy_wav.read(str(p))
        arr = np.asarray(data)
        if np.issubdtype(arr.dtype, np.integer):
            maxv = float(np.iinfo(arr.dtype).max)
            # 对称型PCM，最小值的绝对值可能为 maxv+1（如int16:-32768..32767），采用 max(|min|,|max|)
            minv = float(np.iinfo(arr.dtype).min)
            denom = max(abs(minv), abs(maxv))
            arr = arr.astype(np.float64) / max(denom, 1.0)
        else:
            arr = arr.astype(np.float64)
            arr = np.clip(arr, -1.0, 1.0)
        if arr.ndim == 1:
            arr = arr[:, None]
    else:
        # 极简回退：尝试 wave 模块（仅PCM），不处理复杂格式
        import wave as _wave  # lazy

        with _wave.open(str(p), "rb") as wf:
            fs = wf.getframerate()
            nframes = wf.getnframes()
            nch = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            raw = wf.readframes(nframes)
        dtype = {1: np.int8, 2: np.int16, 3: np.int32, 4: np.int32}.get(sampwidth, np.int16)
        arr = np.frombuffer(raw, dtype=dtype)
        if nch > 1:
            arr = arr.reshape(-1, nch)
        else:
            arr = arr[:, None]
        maxv = float(np.iinfo(dtype).max)
        minv = float(np.iinfo(dtype).min)
        denom = max(abs(minv), abs(maxv))
        arr = arr.astype(np.float64) / max(denom, 1.0)

    # 仅保留前2个通道
    if arr.shape[1] > 2:
        arr = arr[:, :2]
    return {"samples": arr.astype(np.float64), "fs": float(fs)}


def _sniff_delimiter(sample_text: str) -> str:
    try:
        dialect = _csv.Sniffer().sniff(sample_text, delimiters=",;\t ")
        return dialect.delimiter
    except Exception:
        # 默认逗号
        return ","


def read_csv(path: str | Path, fs: Optional[float] = None) -> dict:
    """读取 CSV 波形文件。

    支持：
      - 形式A：[t, ch1[, ch2]]（首列时间，单位秒）→ 自动估计 Fs；
      - 形式B：[ch1[, ch2]]，需提供 fs 参数；
    自动分隔符与表头处理，返回 {"samples": np.ndarray(N,C), "fs": float}。
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)

    # 读取部分内容用于分隔符/表头嗅探
    with p.open("r", encoding="utf-8", errors="ignore") as f:
        head = f.read(4096)
    delim = _sniff_delimiter(head)

    # 首先尝试无表头读入；失败则使用 genfromtxt 容错
    try:
        arr = np.loadtxt(str(p), delimiter=delim)
    except Exception:
        arr = np.genfromtxt(str(p), delimiter=delim)

    if arr.ndim == 1:
        arr = arr[:, None]
    ncol = arr.shape[1]
    if ncol == 0:
        raise ValueError("CSV contains no data")

    def _is_time_column(x: np.ndarray) -> bool:
        if x.ndim != 1 or len(x) < 3:
            return False
        # 单调递增且步长近似常数
        dx = np.diff(x)
        if not np.all(dx > 0):
            return False
        med = np.median(dx)
        if med <= 0:
            return False
        spread = np.max(np.abs(dx - med)) / med
        return spread < 0.1  # 允许10%波动

    if ncol >= 2 and _is_time_column(arr[:, 0]):
        t = arr[:, 0].astype(np.float64)
        data = arr[:, 1:3].astype(np.float64)  # 最多两通道
        if fs is None:
            # 采用中位采样间隔估算Fs
            dt = np.median(np.diff(t))
            fs_est = 1.0 / max(dt, 1e-12)
        else:
            fs_est = float(fs)
    else:
        data = arr[:, :2].astype(np.float64)
        if fs is None:
            raise ValueError("CSV without time column requires fs parameter")
        fs_est = float(fs)

    return {"samples": data, "fs": fs_est}


def resample_to(samples: np.ndarray, fs_src: float, fs_dst: float, n_dst: Optional[int] = None) -> Tuple[np.ndarray, float]:
    """重采样到目标采样率/点数。

    - 优先使用 scipy.signal.resample_poly（比 FFT resample 更稳健）；
    - 回退方案：线性插值到目标时间轴。
    - 若 n_dst 未提供，按比例计算。
    """
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    N = x.shape[0]
    if n_dst is None:
        ratio = float(fs_dst) / float(fs_src)
        n_dst = max(1, int(round(N * ratio)))

    if _HAVE_SCIPY:
        from fractions import Fraction

        frac = Fraction(fs_dst, fs_src).limit_denominator(1000)
        up, down = frac.numerator, frac.denominator
        y = np.empty((n_dst, x.shape[1]), dtype=np.float64)
        for c in range(x.shape[1]):
            yc = _scipy_signal.resample_poly(x[:, c], up, down)
            # 调整到期望长度（截断/补齐）
            if len(yc) != n_dst:
                if len(yc) > n_dst:
                    yc = yc[:n_dst]
                else:
                    pad = np.zeros(n_dst - len(yc), dtype=np.float64)
                    yc = np.concatenate([yc, pad], axis=0)
            y[:, c] = yc
        return y, float(fs_dst)
    else:
        # 线性插值回退
        t_src = np.arange(N, dtype=np.float64) / float(fs_src)
        t_dst = np.arange(n_dst, dtype=np.float64) / float(fs_dst)
        y = np.empty((n_dst, x.shape[1]), dtype=np.float64)
        for c in range(x.shape[1]):
            y[:, c] = np.interp(t_dst, t_src, x[:, c])
        return y, float(fs_dst)

