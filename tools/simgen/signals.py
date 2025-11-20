"""signals.py（双通道与噪声，A交付）

功能概述
- 生成基础波形：sine / square(duty) / triangle / sawtooth。
- 支持双通道：enable_ch2、delta_phi_deg、delta_amp_db 或 delta_amp_ratio。
- 支持可选 AWGN 噪声注入：awgn(x, snr_db|noise_power, seed)，并在 generate 中按 cfg.noise 调用。
- 输出为 float32，相对满量程（relative FS）范围 [-1.0, 1.0]，峰值 1.0 视为 0 dBFS。

接口契约
- generate(cfg) -> np.ndarray[float32]
  - 返回形状：(N,)（单通道）或 (N, 2)（双通道）。值域裁剪至 [-1, 1]。
  - cfg（最小必要）：
    * type: "sine" | "square" | "triangle" | "sawtooth"
    * N: int              # 样本点数
    * Fs: float           # 采样率 (Hz)
    * f0: float           # 基波频率 (Hz)
    * amp: float=1.0      # 峰值幅度（相对 FS）
    * phase_deg: float=0  # 初相（度）
    * duty: float=0.5     # 仅 square 使用，占空比 (0,1)
    * seed: int|None      # 统一随机种子（用于噪声等），噪声可被 noise.seed 覆盖
    * enable_ch2: bool=False
    * delta_phi_deg: float=0.0
    * delta_amp_db: float|None=None
    * delta_amp_ratio: float|None=None
    * noise: dict|None    # 可选，形如 { snr_db: float|None, noise_power: float|None, seed: int|None }

  - 兼容旧签名：generate(wave, fs, n, f0, amp, duty=0.5) 仍可用（单通道，不含噪声），
    该形式会被包装为 cfg 后调用。

- awgn(x, snr_db=None, noise_power=None, seed=None) -> np.ndarray[float32]
  - 若给定 snr_db，则根据 x 的平均功率估算噪声功率。
  - 若两者都给出，以 noise_power 优先。
  - 返回 x + n（不裁剪），便于单独评估 SNR；generate 内部在叠加后会做限幅裁剪。

注意
- 为避免极端溢出，建议在较高噪声时降低信号幅度（例如 amp<=0.8）；本实现最终会裁剪到 [-1,1]。
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Union

import numpy as np

__all__ = ["generate", "awgn"]


# ----------------------------- 波形内核 -----------------------------
def _phase_frac(n: np.ndarray, f0: float, Fs: float, phase_deg: float) -> np.ndarray:
    """计算相位小数（[0,1)）。frac = (f0/Fs * n + phase_deg/360) mod 1"""
    return (f0 / float(Fs) * n + (phase_deg / 360.0)) % 1.0


def _sine(frac: np.ndarray, amp: float) -> np.ndarray:
    return amp * np.sin(2.0 * np.pi * frac, dtype=np.float64)


def _square(frac: np.ndarray, amp: float, duty: float) -> np.ndarray:
    d = float(np.clip(duty, 1e-6, 1.0 - 1e-6))
    return amp * (np.where(frac < d, 1.0, -1.0))


def _triangle(frac: np.ndarray, amp: float) -> np.ndarray:
    return amp * (4.0 * np.abs(frac - 0.5) - 1.0)


def _sawtooth(frac: np.ndarray, amp: float) -> np.ndarray:
    return amp * (2.0 * frac - 1.0)


def _amp_from_db(delta_amp_db: Optional[float], delta_amp_ratio: Optional[float]) -> float:
    if delta_amp_ratio is not None:
        return float(delta_amp_ratio)
    if delta_amp_db is None:
        return 1.0
    return float(10.0 ** (float(delta_amp_db) / 20.0))


# ----------------------------- 噪声工具 -----------------------------
def awgn(
    x: np.ndarray,
    snr_db: Optional[float] = None,
    noise_power: Optional[float] = None,
    seed: Optional[int] = None,
) -> np.ndarray:
    """向 x 注入 AWGN，返回 x + n（float32，不裁剪）。

    - snr_db 与 noise_power 二择一，若两者同时给出，以 noise_power 为准。
    - 采用 numpy 的 Generator（PCG64）并使用 seed 以保证可复现。
    """
    x = np.asarray(x, dtype=np.float64)
    if noise_power is None and snr_db is not None:
        sig_power = float(np.mean(x * x)) if x.size else 0.0
        if sig_power > 0.0:
            noise_power = sig_power / (10.0 ** (float(snr_db) / 10.0))
        else:
            noise_power = 0.0
    if noise_power is None or noise_power <= 0.0:
        return x.astype(np.float32, copy=False)

    rng = np.random.default_rng(seed)
    n = rng.normal(0.0, math.sqrt(noise_power), size=x.shape)
    y = x + n
    return y.astype(np.float32, copy=False)


# ----------------------------- 生成主体 -----------------------------
def _generate_one(cfg: Dict) -> np.ndarray:
    N = int(cfg.get("N"))
    Fs = float(cfg.get("Fs"))
    f0 = float(cfg.get("f0"))
    amp = float(cfg.get("amp", 1.0))
    phase_deg = float(cfg.get("phase_deg", 0.0))
    typ = str(cfg.get("type", "sine")).lower()

    n = np.arange(N, dtype=np.float64)
    frac = _phase_frac(n, f0, Fs, phase_deg)

    if typ == "sine":
        y = _sine(frac, amp)
    elif typ == "square":
        duty = float(cfg.get("duty", 0.5))
        y = _square(frac, amp, duty)
    elif typ == "triangle":
        y = _triangle(frac, amp)
    elif typ == "sawtooth":
        y = _sawtooth(frac, amp)
    else:
        raise ValueError(f"Unsupported signal type: {typ}")

    # 仪器化建模（realism）：理想 → realism → 噪声 → 限幅裁剪
    try:
        from .realism import apply_realism  # 延迟导入，避免最小使用场景的依赖
        y = apply_realism(y, cfg, n)
    except Exception:
        # realism 未开启或模块不可用时直接跳过
        pass

    # 噪声注入（可选）：cfg.noise = {snr_db|noise_power, seed}
    noise_cfg = cfg.get("noise")
    if noise_cfg:
        snr_db = noise_cfg.get("snr_db")
        noise_power = noise_cfg.get("noise_power")
        seed = noise_cfg.get("seed", cfg.get("seed"))  # 统一 seed，可被 noise.seed 覆盖
        y = awgn(y, snr_db=snr_db, noise_power=noise_power, seed=seed).astype(np.float64)

    # 限幅至相对 FS 区间 [-1, 1]
    return np.clip(y, -1.0, 1.0).astype(np.float32, copy=False)


def generate(
    cfg_or_wave: Union[Dict, str],
    fs: Optional[float] = None,
    n: Optional[int] = None,
    f0: Optional[float] = None,
    amp: Optional[float] = None,
    duty: float = 0.5,
) -> np.ndarray:
    """按配置生成信号（支持单/双通道与可选噪声）。

    两种用法：
    1) generate(cfg: dict) → 推荐（完整功能）
       - 支持双通道与噪声注入。
    2) generate(wave, fs, n, f0, amp, duty=0.5) → 兼容旧签名（仅单通道，无噪声）。
    """
    # 旧签名包装为 cfg
    if not isinstance(cfg_or_wave, dict):
        wave = str(cfg_or_wave)
        if fs is None or n is None or f0 is None or amp is None:
            raise TypeError("legacy signature requires (wave, fs, n, f0, amp[, duty])")
        cfg = {
            "type": wave,
            "Fs": float(fs),
            "N": int(n),
            "f0": float(f0),
            "amp": float(amp),
            "duty": float(duty),
            "enable_ch2": False,
        }
    else:
        cfg = dict(cfg_or_wave)

    y1 = _generate_one(cfg)

    # 单通道
    if not bool(cfg.get("enable_ch2", False)):
        return y1

    # 双通道：相位与幅度差
    delta_phi_deg = float(cfg.get("delta_phi_deg", 0.0))
    delta_amp_db = cfg.get("delta_amp_db")
    delta_amp_ratio = cfg.get("delta_amp_ratio")

    ch2_cfg = dict(cfg)
    ch2_cfg["phase_deg"] = float(cfg.get("phase_deg", 0.0)) + delta_phi_deg
    ch2_cfg["amp"] = float(cfg.get("amp", 1.0)) * _amp_from_db(delta_amp_db, delta_amp_ratio)

    y2 = _generate_one(ch2_cfg)
    return np.stack([y1, y2], axis=-1)
