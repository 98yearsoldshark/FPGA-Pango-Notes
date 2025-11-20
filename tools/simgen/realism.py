"""realism.py（仪器化建模，A 交付）

提供若干“贴近仪器”的效果模型，可在信号生成后有选择地叠加：
- 采样抖动（jitter）：白噪相位抖动（RMS ps），对正弦相位生效；
- 软限幅（soft-clip）：tanh 近似的软饱和，避免生硬削顶；
- 硬限幅（hard-clip）：阈值裁剪；
- 谐波注入（harmonics）：按表或按目标 THD 分配到 2..5 次谐波；
- 杂散（spurs）：在指定频点注入若干小幅度正弦分量；
- DC 漂移（dc）：常值偏置与慢变漂移（正弦）。

使用方式
- 在 signals.generate(cfg) 中，若 cfg["realism"] 存在，则调用 apply_realism(y, cfg, n)。
- 推荐顺序：理想 → realism → 噪声 → 最终限幅裁剪。

参数表（cfg.realism）
- jitter
  - 键：rms_ps（默认None，单位ps，范围[0, inf)），seed（默认cfg.seed）
  - 含义：对白噪声采样抖动的RMS值；仅对 type=="sine" 生效，重合成正弦相位。
  - 示例：{rms_ps: 100.0, seed: 123}
- soft_clip
  - 键：enable（默认true），strength（默认2.0，范围(0, +inf)）
  - 含义：tanh 软限幅；强度越大越接近硬限幅。内部做幅度归一以维持 [-1,1] 附近。
  - 示例：{enable: true, strength: 3.0}
- hard_clip
  - 键：threshold（默认None，范围(0, 1]）
  - 含义：阈值裁剪；若未设置则不启用。
  - 示例：{threshold: 0.98}
- harmonics
  - 键：orders（默认[2,3,4,5]），amps_linear（相对基波的线性幅度表），
        amps_db（相对基波的dB表），target_thd_db（若给出则均分到orders）,
        phase_deg（默认0），phases_deg（每次谐波相位表）
  - 含义：给 2..5 次谐波注入幅度，或按目标THD将幅度均分到所选orders。
  - 示例：{target_thd_db: -40, orders: [2,3,4,5]}
- spurs
  - 键：数组元素为 {f_hz 或 f_rel, amp 或 amp_dbfs, phase_deg}
  - 含义：在给定频点注入小幅正弦分量。f_rel 为相对Fs的归一化频率。
  - 示例：[{f_hz: 3000.0, amp_dbfs: -50.0}]
- dc
  - 键：offset（默认0）、drift_amp（默认0）、drift_hz（默认0）、phase_deg（默认0）
  - 含义：加入直流偏置与慢变正弦漂移。
  - 示例：{offset: 0.005, drift_amp: 0.002, drift_hz: 0.2}

完整示例（片段）
realism: {
  jitter: {rms_ps: 100.0, seed: 123},
  soft_clip: {enable: true, strength: 2.5},
  hard_clip: {threshold: 0.98},
  harmonics: {target_thd_db: -40, orders: [2,3,4,5]},
  spurs: [ {f_hz: 3000.0, amp_dbfs: -50, phase_deg: 0} ],
  dc: {offset: 0.005, drift_amp: 0.002, drift_hz: 0.2, phase_deg: 0}
}

注意
- jitter 仅对正弦（type == "sine"）进行相位抖动重合成；其他波形暂不处理（保持输入）。
- 本模块默认在 float64 精度中间态进行计算，返回 float64；由调用方做最终 dtype/裁剪。
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional

import numpy as np

__all__ = ["apply_realism"]


def _get(cfg: Dict, *keys, default=None):
    d = cfg
    for k in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(k)
        if d is None:
            return default
    return d


def _amp_db_to_linear(db: float) -> float:
    return 10.0 ** (float(db) / 20.0)


def _ensure_array(x, dtype=np.float64):
    return np.asarray(x, dtype=dtype)


def _apply_jitter_sine(y: np.ndarray, cfg: Dict, realism: Dict, n: np.ndarray) -> np.ndarray:
    """对白噪声采样抖动进行正弦相位重合成。

    相位扰动：Δφ[n] = 2π f0 · Δt[n]，Δt~N(0, σ_t)，σ_t = rms_ps * 1e-12。
    """
    typ = str(cfg.get("type", "sine")).lower()
    if typ != "sine":
        return y

    rms_ps = _get(realism, "jitter", "rms_ps", default=None)
    if rms_ps in (None, 0, 0.0):
        # 兼容简写：realism.jitter_ps
        rms_ps = realism.get("jitter_ps")
    if rms_ps in (None, 0, 0.0):
        return y

    Fs = float(cfg.get("Fs"))
    f0 = float(cfg.get("f0"))
    amp = float(cfg.get("amp", 1.0))
    phase_deg = float(cfg.get("phase_deg", 0.0))
    seed = _get(realism, "jitter", "seed", default=cfg.get("seed"))

    sigma_t = float(rms_ps) * 1e-12
    rng = np.random.default_rng(seed)
    dt = rng.normal(0.0, sigma_t, size=n.shape)

    t = n / Fs
    phase = 2.0 * np.pi * (f0 * (t + dt)) + (phase_deg * np.pi / 180.0)
    y_jit = amp * np.sin(phase)
    return _ensure_array(y_jit)


def _apply_soft_clip(y: np.ndarray, realism: Dict) -> np.ndarray:
    sc = realism.get("soft_clip")
    if not sc:
        return y
    enable = bool(sc.get("enable", True))
    if not enable:
        return y
    strength = float(sc.get("strength", 2.0))  # 越大越接近硬限幅
    # 归一化以保持输出仍在 [-1,1] 附近
    denom = np.tanh(strength) if strength > 0 else 1.0
    return _ensure_array(np.tanh(strength * y) / denom)


def _apply_hard_clip(y: np.ndarray, realism: Dict) -> np.ndarray:
    hc = realism.get("hard_clip")
    thr = None
    if isinstance(hc, dict):
        thr = hc.get("threshold")
    if thr is None:
        thr = realism.get("hard_clip_threshold")
    if thr is None:
        return y
    thr = float(thr)
    return _ensure_array(np.clip(y, -thr, thr))


def _apply_harmonics(y: np.ndarray, cfg: Dict, realism: Dict, n: np.ndarray) -> np.ndarray:
    hconf = realism.get("harmonics")
    if not hconf:
        return y

    Fs = float(cfg.get("Fs"))
    f0 = float(cfg.get("f0"))
    amp_fund = float(cfg.get("amp", 1.0))
    t = n / Fs

    # 目标分配：orders 默认为 2..5
    orders = hconf.get("orders") or [2, 3, 4, 5]
    orders = [int(o) for o in orders]

    # 1) 直接表（线性或 dB）
    amps_lin = hconf.get("amps_linear") or {}
    amps_db = hconf.get("amps_db") or {}

    # 2) 按目标 THD 平均分配到 orders
    target_thd_db = hconf.get("target_thd_db")
    if target_thd_db is not None:
        thd_lin = _amp_db_to_linear(float(target_thd_db))  # sqrt(sum(Ah^2))/A1
        if len(orders) > 0:
            a = thd_lin / math.sqrt(len(orders))
            for o in orders:
                # 若表中未指定，使用均分幅度
                amps_lin.setdefault(str(o), a)

    y_out = y.astype(np.float64)
    for o in orders:
        # 优先线性，其次 dB（相对基波）
        a_rel = amps_lin.get(str(o))
        if a_rel is None and str(o) in amps_db:
            a_rel = _amp_db_to_linear(float(amps_db[str(o)]))
        if a_rel is None:
            continue
        phase_deg = float(hconf.get("phase_deg", 0.0))
        # 若有 per-order 相位表，优先
        phases_map = hconf.get("phases_deg", {})
        if str(o) in phases_map:
            phase_deg = float(phases_map[str(o)])
        y_out += amp_fund * float(a_rel) * np.sin(2.0 * np.pi * (o * f0) * t + np.deg2rad(phase_deg))

    return y_out


def _apply_spurs(y: np.ndarray, cfg: Dict, realism: Dict, n: np.ndarray) -> np.ndarray:
    spurs = realism.get("spurs")
    if not spurs:
        return y

    Fs = float(cfg.get("Fs"))
    t = n / Fs
    y_out = y.astype(np.float64)
    for s in spurs:
        if not isinstance(s, dict):
            continue
        amp = s.get("amp")
        if amp is None and s.get("amp_dbfs") is not None:
            amp = _amp_db_to_linear(float(s["amp_dbfs"]))
        if amp is None:
            continue
        # 频率：支持 f_hz 或 f_rel（相对 Fs）
        if "f_hz" in s:
            f = float(s["f_hz"]) 
        elif "f_rel" in s:
            f = float(s["f_rel"]) * Fs
        else:
            continue
        phase_deg = float(s.get("phase_deg", 0.0))
        y_out += float(amp) * np.sin(2.0 * np.pi * f * t + np.deg2rad(phase_deg))
    return y_out


def _apply_dc(y: np.ndarray, cfg: Dict, realism: Dict, n: np.ndarray) -> np.ndarray:
    dcc = realism.get("dc")
    if not dcc:
        return y
    offset = float(dcc.get("offset", 0.0))
    amp = float(dcc.get("drift_amp", 0.0))
    if amp == 0.0 and offset == 0.0:
        return y
    Fs = float(cfg.get("Fs"))
    t = n / Fs
    drift_hz = float(dcc.get("drift_hz", 0.0))
    phase_deg = float(dcc.get("phase_deg", 0.0))
    drift = amp * np.sin(2.0 * np.pi * drift_hz * t + np.deg2rad(phase_deg)) if drift_hz > 0 else 0.0
    return _ensure_array(y + offset + drift)


def apply_realism(y: np.ndarray, cfg: Dict, n: np.ndarray) -> np.ndarray:
    """按 realism 配置对信号进行“仪器化”处理。

    参数
    ----
    y : np.ndarray
        理想生成的波形（float64/float32）。
    cfg : dict
        生成配置（至少包含 type/N/Fs/f0/amp/phase_deg），用于谐波、抖动等重合成。
    n : np.ndarray
        样本索引（0..N-1，float64/float32皆可）。

    返回
    ----
    np.ndarray
        处理后的波形（float64）。
    """
    realism = cfg.get("realism")
    if not realism:
        return y

    y64 = _ensure_array(y)

    # 1) jitter（正弦重合成）
    y64 = _apply_jitter_sine(y64, cfg, realism, n)

    # 2) 谐波与 spur 注入
    y64 = _apply_harmonics(y64, cfg, realism, n)
    y64 = _apply_spurs(y64, cfg, realism, n)

    # 3) DC 偏置/漂移
    y64 = _apply_dc(y64, cfg, realism, n)

    # 4) 软/硬限幅（软限幅优先，最后硬限幅）
    y64 = _apply_soft_clip(y64, realism)
    y64 = _apply_hard_clip(y64, realism)

    return y64
