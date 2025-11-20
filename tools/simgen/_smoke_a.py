"""_smoke_a.py（冒烟测试 - A）

目标
- 验证 A 交付：
  1) 基础生成与量化可用；
  2) 双通道 Δφ=30° 简测；
  3) AWGN SNR 约等匹配（±1 dB）。

运行方式
  python tools/simgen/_smoke_a.py

预期
- 无异常；浮点范围在 [-1, 1] 内；整型在对应位宽范围内。

TODO
- 后续可扩：square/triangle/sawtooth 与双通道场景。
"""

from __future__ import annotations

import os
import sys
import numpy as np

# Ensure repository root is on sys.path when executed as a file
_HERE = os.path.dirname(__file__)
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir, os.pardir))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tools.simgen.signals import generate
from tools.simgen.quantize import map_to_adc


def smoke_single_channel() -> None:
    cfg_sig = {
        "type": "sine",
        "N": 8192,
        "Fs": 96_000.0,
        "f0": 1_000.0,
        "amp": 0.9,
        "phase_deg": 0.0,
        "enable_ch2": False,
    }

    x = generate(cfg_sig)

    # Sanity
    assert x.ndim == 1, f"Expected (N,), got shape {x.shape}"
    assert x.dtype == np.float32, f"Expected float32, got {x.dtype}"
    xmin, xmax = float(x.min()), float(x.max())
    if xmin < -1.0 - 1e-6 or xmax > 1.0 + 1e-6:
        raise ValueError(f"Out of range after generation: min={xmin}, max={xmax}")

    q_cfg = {"bits": 8, "signed": True}
    q = map_to_adc(x, q_cfg)

    # Print results
    print({
        "shape": x.shape,
        "dtype": str(x.dtype),
        "min": round(xmin, 6),
        "max": round(xmax, 6),
    })
    print("float_first10:", np.array2string(x[:10], precision=6, floatmode="fixed"))
    print("int8_first10:", q[:10].tolist())

    vpp = float(x.max() - x.min())
    print({"Vpp_est": round(vpp, 6)})


def _phase_deg_fft(x: np.ndarray, Fs: float) -> float:
    """简易相位估计：取主峰bin的相位（不做窗/插值）。"""
    X = np.fft.rfft(x.astype(np.float64))
    mag = np.abs(X)
    # 排除 DC 分量
    k = int(np.argmax(mag[1:]) + 1)
    return float(np.degrees(np.angle(X[k])))


def smoke_dual_channel_phase() -> None:
    cfg = {
        "type": "sine",
        "N": 8192,
        "Fs": 96_000.0,
        "f0": 1_000.0,
        "amp": 0.8,
        "phase_deg": 0.0,
        "enable_ch2": True,
        "delta_phi_deg": 30.0,
        "delta_amp_db": 0.0,
    }
    x2 = generate(cfg)
    assert x2.ndim == 2 and x2.shape[1] == 2
    ch1, ch2 = x2[:, 0], x2[:, 1]
    pk1, pk2 = float(np.max(ch1)), float(np.max(ch2))
    phi1, phi2 = _phase_deg_fft(ch1, cfg["Fs"]), _phase_deg_fft(ch2, cfg["Fs"])
    dphi = ((phi2 - phi1 + 180) % 360) - 180  # wrap to [-180,180)
    print({"CH1_pk": round(pk1, 6), "CH2_pk": round(pk2, 6), "dphi_est_deg": round(dphi, 2)})


def smoke_awgn_snr() -> None:
    # 适度幅度避免裁剪；目标 SNR = 20 dB
    base = {
        "type": "sine",
        "N": 8192,
        "Fs": 96_000.0,
        "f0": 1_000.0,
        "amp": 0.5,
        "phase_deg": 0.0,
        "seed": 123,
    }
    clean = generate({**base, "enable_ch2": False})
    noisy = generate({**base, "enable_ch2": False, "noise": {"snr_db": 20.0, "seed": 123}})
    # 测 SNR（简单差分法；不考虑极端裁剪影响）
    noise = noisy - clean
    sp = float(np.mean(clean.astype(np.float64) ** 2))
    npow = float(np.mean(noise.astype(np.float64) ** 2))
    snr_db_est = 10.0 * np.log10(sp / max(npow, 1e-20))
    print({"SNR_target_dB": 20.0, "SNR_est_dB": round(snr_db_est, 2)})


def _fft_dbfs(y: np.ndarray) -> np.ndarray:
    """简易 dBFS 频谱（未做窗/补偿，仅用于对比演示）。"""
    Y = np.fft.rfft(y.astype(np.float64)) / y.size
    mag = np.abs(Y)
    # 避免 log(0)
    mag = np.maximum(mag, 1e-20)
    return 20.0 * np.log10(mag)


def smoke_realism_demo() -> None:
    # 基线：理想 1 kHz，便于观察谐波/杂散/软限幅
    base = {
        "type": "sine",
        "N": 8192,
        "Fs": 96_000.0,
        "f0": 1_000.0,
        "amp": 0.9,
        "phase_deg": 0.0,
        "seed": 42,
    }
    clean = generate(base)
    # realism：软限幅 + THD 目标 + spur + jitter（仅影响正弦）
    cfg_r = {
        **base,
        "realism": {
            "soft_clip": {"enable": True, "strength": 3.0},
            "harmonics": {"target_thd_db": -40, "orders": [2, 3, 4, 5]},
            "spurs": [{"f_hz": 3000.0, "amp_dbfs": -50.0}],
            "jitter": {"rms_ps": 100.0, "seed": 7},
        },
    }
    shaped = generate(cfg_r)

    db_clean = _fft_dbfs(clean)
    db_shaped = _fft_dbfs(shaped)

    # 读出 2f0 与 3kHz spur 的幅度近似（bin 就近）
    def bin_of(freq, Fs, N):
        return int(round(freq * N / Fs))

    N, Fs = base["N"], base["Fs"]
    b_h2 = bin_of(2 * base["f0"], Fs, N)
    b_spur = bin_of(3000.0, Fs, N)
    h2_db = float(db_shaped[b_h2])
    spur_db = float(db_shaped[b_spur])

    # 简易噪声底估计：去除 DC/基波±1/谐波±1 的其他 bin 平均值
    excl = {0, bin_of(base["f0"], Fs, N), b_h2}
    mask = np.ones_like(db_clean, dtype=bool)
    for b in list(excl):
        for d in (-1, 0, 1):
            i = b + d
            if 0 <= i < mask.size:
                mask[i] = False
    nf_clean = float(np.mean(db_clean[mask]))
    nf_shaped = float(np.mean(db_shaped[mask]))

    print({
        "H2_dBFS": round(h2_db, 1),
        "Spur_3k_dBFS": round(spur_db, 1),
        "NoiseFloor_clean_dBFS": round(nf_clean, 1),
        "NoiseFloor_shaped_dBFS": round(nf_shaped, 1),
    })


if __name__ == "__main__":
    smoke_single_channel()
    smoke_dual_channel_phase()
    smoke_awgn_snr()
    smoke_realism_demo()
