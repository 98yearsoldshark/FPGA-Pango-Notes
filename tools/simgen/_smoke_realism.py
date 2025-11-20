"""_smoke_realism.py（realism 预设与对比演示）

目的
- 加载 tools/examples/presets/*.yaml 预设，分别在“开/关 realism”下生成波形；
- 对比关键频谱 bin（谐波/杂散）与底噪抬升，便于人工验收；
- 该脚本依赖 PyYAML，若缺失则回退到内置预设字典。

运行
  python tools/simgen/_smoke_realism.py
"""

from __future__ import annotations

import glob
import os
import sys
from typing import Any, Dict, List

import numpy as np

# 确保 repo 根目录可导入
_HERE = os.path.dirname(__file__)
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir, os.pardir))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

try:
    import yaml  # type: ignore
except Exception:  # 允许无 PyYAML 环境下运行（使用内置预设）
    yaml = None  # type: ignore

from tools.simgen import generate


def _fft_dbfs(y: np.ndarray) -> np.ndarray:
    Y = np.fft.rfft(y.astype(np.float64)) / y.size
    mag = np.abs(Y)
    mag = np.maximum(mag, 1e-20)
    return 20.0 * np.log10(mag)


def _bin_of(freq: float, Fs: float, N: int) -> int:
    return int(round(freq * N / Fs))


def _load_presets() -> List[Dict[str, Any]]:
    presets: List[Dict[str, Any]] = []
    pdir = os.path.join(_ROOT, "tools", "examples", "presets")
    paths = sorted(glob.glob(os.path.join(pdir, "*.yaml")))
    if yaml is not None and paths:
        for p in paths:
            with open(p, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            name = os.path.splitext(os.path.basename(p))[0]
            meta = cfg.get("meta")
            presets.append({"cfg": cfg, "name": name, "meta": meta})
        return presets

    # 回退：内置预设
    presets.append({
        "cfg": {"type": "sine", "Fs": 96_000.0, "N": 8192, "f0": 1_000.0, "amp": 0.9, "seed": 42},
        "name": "fallback_sine_fullscale",
        "meta": "满幅单音基线（回退内置）",
    })
    presets.append({
        "cfg": {"type": "sine", "Fs": 96_000.0, "N": 8192, "f0": 1_000.0, "amp": 0.7, "seed": 42,
                 "realism": {"harmonics": {"target_thd_db": -40, "orders": [2,3,4,5]}}},
        "name": "fallback_thd_-40db",
        "meta": "THD=-40 dB 等分（回退内置）",
    })
    presets.append({
        "cfg": {"type": "sine", "Fs": 96_000.0, "N": 8192, "f0": 1_000.0, "amp": 0.8, "seed": 42,
                 "realism": {"spurs": [{"f_hz": 3000.0, "amp_dbfs": -50.0}] }},
        "name": "fallback_spur_3khz",
        "meta": "spur@3 kHz -50 dBFS（回退内置）",
    })
    presets.append({
        "cfg": {"type": "sine", "Fs": 96_000.0, "N": 8192, "f0": 20_000.0, "amp": 0.8, "seed": 42,
                 "realism": {"jitter": {"rms_ps": 100.0, "seed": 123}}},
        "name": "fallback_jitter_100ps",
        "meta": "jitter=100 ps（回退内置）",
    })
    presets.append({
        "cfg": {"type": "sine", "Fs": 96_000.0, "N": 8192, "f0": 1_000.0, "amp": 0.95, "seed": 42,
                 "realism": {"soft_clip": {"enable": True, "strength": 3.0}}},
        "name": "fallback_soft_clip",
        "meta": "soft-clip tanh=3.0（回退内置）",
    })
    return presets


def main() -> None:
    presets = _load_presets()
    # 顶部打印预设简述
    print("=== 预设简述 ===")
    for i, item in enumerate(presets, start=1):
        name = item.get("name", f"preset_{i}")
        meta = item.get("meta") or "(未提供描述)"
        print(f"- {i}. {name}: {meta}")

    for i, item in enumerate(presets, start=1):
        cfg = item.get("cfg") or item  # 兼容旧返回结构
        name = item.get("name", f"preset_{i}")
        Fs = float(cfg.get("Fs"))
        N = int(cfg.get("N"))
        f0 = float(cfg.get("f0"))
        # 关闭 realism 的基线
        base_cfg = dict(cfg)
        base_cfg.pop("realism", None)
        y0 = generate(base_cfg)
        y1 = generate(cfg)

        spec0 = _fft_dbfs(y0)
        spec1 = _fft_dbfs(y1)

        def pick(freq: float) -> float:
            b = _bin_of(freq, Fs, N)
            return float(spec1[b])

        # 一般性关键点：基波与二次谐波、3 kHz spur、底噪
        b0 = _bin_of(f0, Fs, N)
        b2 = _bin_of(2 * f0, Fs, N)
        spur_3k = _bin_of(3000.0, Fs, N)

        # 噪声底估计：排除 DC、基波±1、二次谐波±1
        excl = {0, b0, b2}
        mask = np.ones_like(spec1, dtype=bool)
        for b in list(excl):
            for d in (-1, 0, 1):
                k = b + d
                if 0 <= k < mask.size:
                    mask[k] = False
        nf0 = float(np.mean(spec0[mask]))
        nf1 = float(np.mean(spec1[mask]))

        out = {
            "name": name,
            "f0_dBFS": round(float(spec1[b0]), 1),
            "H2_dBFS": round(float(spec1[b2]), 1),
            "Spur3k_dBFS": round(float(spec1[spur_3k]), 1),
            "NF_clean_dBFS": round(nf0, 1),
            "NF_realism_dBFS": round(nf1, 1),
            "NF_delta_dB": round(nf1 - nf0, 1),
        }
        print(out)


if __name__ == "__main__":
    main()
