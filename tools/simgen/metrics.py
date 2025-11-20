"""
metrics（中文注释）

提供基础与扩展指标：
- compute_spectrum：薄封装调用 fft.compute_spectrum 并返回 dict。
- compute_spectrum_tuple：返回 (freqs, mag) 供 UI 过渡（线性或 dBFS）。
- estimate_basic：频率（抛物线插值）、a_rms、a_rms_dbfs（保持现状返回结构），并在 meta 附加 bin_width。
- estimate_thd：2..h_max 的三邻域能量统计 THD（dB）。
- estimate_snr：SNR/SNDR（可选剔除 DC 与谐波）。
- estimate_phase_diff：在 f0 附近复谱相位差（采用复正弦投影，适配非整 bin）。
- rms_to_dbfs：dBFS 辅助（代理 fft.to_dbfs）。

示例（自测片段）：
    >>> from tools.simgen.signals import generate
    >>> from tools.simgen.metrics import estimate_basic, estimate_thd, estimate_snr, estimate_phase_diff
    >>> cfg = {"type":"sine","N":8192,"Fs":96_000.0,"f0":1_000.0,"amp":0.8,
    ...        "enable_ch2": True, "delta_phi_deg": 30.0}
    >>> x = generate(cfg)
    >>> eb = estimate_basic(x[:,0], fs=96_000.0, window="hann")
    >>> thd = estimate_thd(x[:,0], fs=96_000.0, window="hann", h_max=5)
    >>> sn  = estimate_snr(x[:,0], fs=96_000.0, window="hann")
    >>> ph  = estimate_phase_diff(x[:,0], x[:,1], fs=96_000.0, window="hann")
"""

from __future__ import annotations

import numpy as np
from typing import Dict, Any, List, Optional, Tuple

from .fft import compute_spectrum as _fft_compute_spectrum
from .fft import to_dbfs as _to_dbfs

__all__ = [
    "compute_spectrum",
    "compute_spectrum_tuple",
    "estimate_basic",
    "estimate_thd",
    "estimate_snr",
    "estimate_phase_diff",
    "rms_to_dbfs",
    "supported_windows",
]


def compute_spectrum(y: np.ndarray, fs: float, window: str, nfft: Optional[int] = None) -> Dict[str, Any]:
    """薄封装：调用 fft.compute_spectrum 并返回 dict。"""
    return _fft_compute_spectrum(y, fs=float(fs), window=window, nfft=nfft or len(y))


def compute_spectrum_tuple(
    y: np.ndarray,
    fs: float,
    window: str,
    nfft: Optional[int] = None,
    use_dbfs: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """过渡接口：返回 (freqs, mag)，mag 可为线性或 dBFS。"""
    spec = _fft_compute_spectrum(y, fs=float(fs), window=window, nfft=nfft or len(y))
    if use_dbfs:
        return spec["freqs"], spec["mag_dbfs"]
    return spec["freqs"], spec["mag_lin"]


def supported_windows() -> List[str]:
    """返回支持的窗口名称列表（供 UI 下拉使用）。"""
    return ["rect", "hann", "hamming", "blackman", "kaiser"]


def rms_to_dbfs(rms: float, full_scale: float = 1.0, floor_db: float = -200.0) -> float:
    """dBFS 代理（FS-peak=1.0 基准）。"""
    return float(_to_dbfs(rms, full_scale=full_scale, floor_db=floor_db))


def _parabolic_interpolation(m: np.ndarray, k: int) -> float:
    if k <= 0 or k >= len(m) - 1:
        return 0.0
    ml = np.log(np.maximum(m[k - 1:k + 2], 1e-30))
    a, b, c = ml[0], ml[1], ml[2]
    denom = (a - 2 * b + c)
    if abs(denom) < 1e-12:
        return 0.0
    delta = 0.5 * (a - c) / denom
    return float(np.clip(delta, -0.5, 0.5))


def _estimate_duty_square(x: np.ndarray) -> Optional[float]:
    x = np.asarray(x, dtype=float)
    x_min, x_max = float(np.min(x)), float(np.max(x))
    if x_max - x_min < 1e-6:
        return None
    thr = 0.5 * (x_max + x_min)
    high_frac = float(np.mean(x >= thr))
    p_hi = float(np.mean(x >= thr + 0.2 * (x_max - x_min)))
    p_lo = float(np.mean(x <= thr - 0.2 * (x_max - x_min)))
    if (p_hi + p_lo) < 0.7:
        return None
    return 100.0 * high_frac


def estimate_basic(y: np.ndarray, fs: float, window: str) -> Dict[str, Any]:
    """基础指标估计：
    - f_est：主峰±1bin 抛物线插值；
    - a_rms：时间域 RMS；a_rms_dbfs：以 FS-peak=1.0 为 0 dBFS；
    - duty：双电平占空比（非双电平返回 None）；
    - meta：附加 bin_width。
    """
    y = np.asarray(y, dtype=float)
    if y.size == 0:
        return {"f_est": 0.0, "a_rms": 0.0, "a_rms_dbfs": float("-inf"), "duty": None, "meta": {"bin_width": float("nan")}}
    spec = _fft_compute_spectrum(y, fs=float(fs), window=window, nfft=y.size)
    mag = spec["mag_lin"]
    bin_width = float(spec["meta"]["bin_width"])

    start = 1 if mag.size > 1 else 0
    k0 = int(np.argmax(mag[start:])) + start
    delta = _parabolic_interpolation(mag, k0) if 0 < k0 < (mag.size - 1) else 0.0
    f_est = (k0 + delta) * bin_width

    a_rms = float(np.sqrt(np.mean(y ** 2)))
    a_rms_dbfs = rms_to_dbfs(a_rms)
    duty = _estimate_duty_square(y)
    return {"f_est": float(f_est), "a_rms": a_rms, "a_rms_dbfs": a_rms_dbfs, "duty": duty, "meta": {"bin_width": bin_width}}


def _sum_power_3bins(mag: np.ndarray, k: int) -> float:
    i0 = max(0, k - 1)
    i1 = min(len(mag) - 1, k + 1)
    return float(np.sum((mag[i0:i1 + 1]) ** 2))


def estimate_thd(y: np.ndarray, fs: float, window: str = "hann", h_max: int = 5) -> Dict[str, Any]:
    y = np.asarray(y, dtype=float)
    spec = _fft_compute_spectrum(y, fs=float(fs), window=window, nfft=y.size)
    freqs = spec["freqs"]
    mag = spec["mag_lin"]
    bin_width = float(spec["meta"]["bin_width"])

    start = 1 if mag.size > 1 else 0
    k0 = int(np.argmax(mag[start:])) + start
    p1 = _sum_power_3bins(mag, k0)
    if p1 <= 0.0:
        return {"thd_db": float("nan"), "h_list_db": [], "meta": {"bin_width": bin_width}}

    delta = _parabolic_interpolation(mag, k0) if 0 < k0 < (mag.size - 1) else 0.0
    f_est = (k0 + delta) * bin_width

    ph = 0.0
    h_list_db: List[float] = []
    for h in range(2, max(2, int(h_max)) + 1):
        fh = h * f_est
        if fh >= freqs[-1] + 1e-12:
            break
        kh = int(round(fh / bin_width))
        ph_k = _sum_power_3bins(mag, kh)
        ph += ph_k
        harm_rms = float(np.sqrt(ph_k) / np.sqrt(2.0))
        h_list_db.append(float(_to_dbfs(harm_rms)))

    thd_db = float(10.0 * np.log10(max(ph, 1e-300) / max(p1, 1e-300)))
    return {"thd_db": thd_db, "h_list_db": h_list_db, "meta": {"bin_width": bin_width, "f_est": f_est}}


def estimate_snr(
    y: np.ndarray,
    fs: float,
    window: str = "hann",
    exclude_dc: bool = True,
    exclude_harmonics: bool = True,
    h_max: int = 5,
) -> Dict[str, Any]:
    spec = _fft_compute_spectrum(y, fs=float(fs), window=window, nfft=len(y))
    mag = spec["mag_lin"]
    freqs = spec["freqs"]
    bin_width = float(spec["meta"]["bin_width"])

    start = 1 if mag.size > 1 else 0
    k0 = int(np.argmax(mag[start:])) + start
    p1 = _sum_power_3bins(mag, k0)
    if p1 <= 0.0:
        return {"snr_db": float("nan"), "sndr_db": float("nan"), "signal_rms": 0.0, "noise_rms": 0.0, "bin_width": bin_width}

    mask = np.ones_like(mag, dtype=bool)
    if exclude_dc and mag.size > 0:
        mask[0] = False
    i0 = max(0, k0 - 1); i1 = min(len(mag) - 1, k0 + 1)
    mask[i0:i1 + 1] = False

    delta = _parabolic_interpolation(mag, k0) if 0 < k0 < (mag.size - 1) else 0.0
    f_est = (k0 + delta) * bin_width

    harm_mask = np.zeros_like(mask)
    for h in range(2, max(2, int(h_max)) + 1):
        fh = h * f_est
        if fh >= freqs[-1] + 1e-12:
            break
        kh = int(round(fh / bin_width))
        j0 = max(0, kh - 1); j1 = min(len(mag) - 1, kh + 1)
        harm_mask[j0:j1 + 1] = True

    noise_pow_excl = float(np.sum((mag[mask & (~harm_mask)]) ** 2))
    noise_pow_incl = float(np.sum((mag[mask]) ** 2))

    snr_db = float(10.0 * np.log10(max(p1, 1e-300) / max(noise_pow_excl, 1e-300)))
    sndr_db = float(10.0 * np.log10(max(p1, 1e-300) / max(noise_pow_incl, 1e-300)))

    signal_rms = float(np.sqrt(p1) / np.sqrt(2.0))
    noise_rms_excl = float(np.sqrt(noise_pow_excl) / np.sqrt(2.0))
    noise_rms_incl = float(np.sqrt(noise_pow_incl) / np.sqrt(2.0))

    return {
        "snr_db": snr_db,
        "sndr_db": sndr_db,
        "signal_rms": signal_rms,
        "noise_rms": noise_rms_excl,
        "noise_rms_incl": noise_rms_incl,
        "bin_width": bin_width,
    }


def estimate_phase_diff(x1: np.ndarray, x2: np.ndarray, fs: float, window: str = "hann", f_hint: Optional[float] = None) -> float:
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    if x1.shape != x2.shape:
        raise ValueError("x1/x2 形状需一致")

    f_est = float(f_hint) if (f_hint is not None and np.isfinite(f_hint)) else float(estimate_basic(x1, fs=float(fs), window=window).get("f_est", 0.0))

    # 与窗口一致的投影，避免整 bin 偏置
    wname = (window or "rect").lower()
    if wname in ("hann", "hanning"):
        w = np.hanning(len(x1))
    elif wname == "hamming":
        w = np.hamming(len(x1))
    elif wname == "blackman":
        w = np.blackman(len(x1))
    else:
        w = np.ones(len(x1))

    n = np.arange(len(x1), dtype=float)
    ang = -2.0 * np.pi * f_est * n / float(fs)
    ej = np.exp(1j * ang)
    c1 = np.sum(w * x1 * ej)
    c2 = np.sum(w * x2 * ej)
    dphi = np.angle(c2) - np.angle(c1)
    dphi = (dphi + np.pi) % (2 * np.pi) - np.pi
    return float(np.degrees(dphi))
