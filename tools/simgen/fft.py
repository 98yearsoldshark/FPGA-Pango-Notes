import numpy as np
from typing import Dict, Any, Optional


def _validate_nfft(n: int, nfft: Optional[int]) -> int:
    if nfft is None:
        return n
    if nfft <= 0:
        raise ValueError("nfft must be positive")
    return int(nfft)


def get_window(name: str, n: int) -> np.ndarray:
    """
    返回长度为 n 的窗函数数组。
    支持的窗口（大小写不敏感）：
      - 'hann'（或 'hanning'）
      - 'hamming'
      - 'blackman'
      - 'kaiser'（可在名称中附带 beta，如 'kaiser:14'、'kaiser(14)'，默认 14）
      - 'rect'（或 'rectangular'/'boxcar'/'none'/'空字符串）
    说明：coherent gain 采用 mean(window)；单边谱幅度标定为“峰值幅度”。
    """
    if n <= 0:
        raise ValueError("window length must be > 0")
    key = (name or "").strip().lower()
    if key in ("hann", "hanning"):
        return np.hanning(n)
    if key in ("hamming",):
        return np.hamming(n)
    if key in ("blackman",):
        return np.blackman(n)
    if key.startswith("kaiser"):
        # 解析 beta：支持 'kaiser', 'kaiser:14', 'kaiser(14)', 'kaiser14'
        beta = 14.0
        # 提取括号或冒号后的数字
        import re
        m = re.search(r"kaiser\s*[:\(]?\s*([0-9]+(?:\.[0-9]+)?)", key)
        if m:
            try:
                beta = float(m.group(1))
            except Exception:
                beta = 14.0
        return np.kaiser(n, beta)
    if key in ("rect", "rectangular", "boxcar", "none", ""):
        return np.ones(n, dtype=float)
    raise ValueError(f"unsupported window: {name}")


def coherent_gain(window: np.ndarray) -> float:
    """
    Coherent gain of a window: mean(window).
    """
    if window.size == 0:
        return 0.0
    return float(np.sum(window) / window.size)


def _single_sided_amplitude_scale(n: int, cg: float, nfft: int) -> np.ndarray:
    """
    Create per-bin scale factors to convert |RFFT| -> peak amplitude (mag_lin)
    with coherent gain compensation.
    For bins 1..Nyquist-1: scale = 2/(N*cg);
    For DC and Nyquist (if present): scale = 1/(N*cg).
    """
    half = nfft // 2
    scale = np.full(half + 1, 2.0 / (n * cg), dtype=float)
    scale[0] = 1.0 / (n * cg)
    if (nfft % 2) == 0:
        scale[-1] = 1.0 / (n * cg)
    return scale


def _prepare_signal(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("x must be 1-D array (single channel pre-quant float)")
    return x


def compute_spectrum(
    x: np.ndarray,
    fs: float,
    window: str = "hann",
    nfft: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Compute single-sided amplitude spectrum with coherent gain compensation.

    Returns dict with keys:
      - 'freqs': frequency axis [Hz], length nfft//2+1
      - 'mag_lin': peak amplitude per bin (relative to full-scale x units)
      - 'mag_dbfs': 20*log10(mag_lin / 1.0), clipped safely
      - 'meta': dict with 'fs','nfft','bin_width','window','cg','scaling'
    """
    x = _prepare_signal(x)
    n = x.size
    nfft = _validate_nfft(n, nfft)
    w = get_window(window, n)
    cg = coherent_gain(w)

    # windowing
    xw = x * w

    # zero-pad/truncate to nfft
    if n < nfft:
        pad = np.zeros(nfft - n, dtype=float)
        xw = np.concatenate([xw, pad])
    elif n > nfft:
        xw = xw[:nfft]

    # RFFT and amplitude scaling to recover sinusoid peak amplitude
    X = np.fft.rfft(xw, n=nfft)
    mag = np.abs(X)
    scale = _single_sided_amplitude_scale(n=min(n, nfft), cg=cg, nfft=nfft)
    mag_lin = mag * scale

    # dBFS 相对 1.0 FS-peak（使用 to_dbfs 统一处理地板）
    mag_dbfs = to_dbfs(mag_lin)

    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    meta = {
        "fs": float(fs),
        "nfft": int(nfft),
        "bin_width": float(fs) / float(nfft),
        "window": str(window),
        "cg": float(cg),
        "scaling": "peak_amplitude_single_sided",
    }
    return {
        "freqs": freqs,
        "mag_lin": mag_lin,
        "mag_dbfs": mag_dbfs,
        "meta": meta,
    }


def to_dbfs(val, full_scale: float = 1.0, floor_db: float = -200.0):
    """
    将幅度（峰值）转换为 dBFS（以 full_scale 为 0 dBFS）。
    - val: 标量或 ndarray，代表峰值幅度（相对 FS 单位）。
    - full_scale: 满量程峰值幅度（默认 1.0 表示 FS-peak）。
    - floor_db: 最低地板，避免 log(0)（默认 -200 dB）。
    返回：与 val 同形状的 dBFS 值。
    """
    v = np.asarray(val, dtype=float) / float(full_scale)
    db = 20.0 * np.log10(np.maximum(v, 1e-20))
    if np.isscalar(val):
        return float(np.maximum(db, floor_db))
    return np.maximum(db, floor_db)
