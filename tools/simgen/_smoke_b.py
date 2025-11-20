from __future__ import annotations

"""
_smoke_b.py（中文注释）

目标：
- 优先调用 A 的 tools.simgen.signals.generate 生成输入；保留本地回退。
- 在 hann/rect/hamming/blackman 窗下计算 FFT 与基础指标，并校验 Δf ≤ 0.25·bin_width。
- 打印各窗下的 A_rms(dBFS) 以便肉眼检查幅值合理性（不同窗、非整 bin 下会略有差异）。
"""

import math
import sys
from typing import Tuple

import os
import pathlib
import numpy as np

# 既支持包内调用，也支持脚本直接运行
try:
    from .fft import compute_spectrum, to_dbfs
    from .metrics import estimate_basic
    from . import signals as SIG  # 优先使用 A 的 generate
except Exception:  # 作为脚本执行
    this_dir = pathlib.Path(__file__).resolve().parent
    repo_root = this_dir.parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from tools.simgen.fft import compute_spectrum, to_dbfs  # type: ignore
    from tools.simgen.metrics import estimate_basic  # type: ignore
    try:
        import tools.simgen.signals as SIG  # type: ignore
    except Exception:
        SIG = None


def _fallback_generate(kind: str, fs: float, n: int, amp: float, f0: float) -> np.ndarray:
    """本地回退信号，仅用于 A 的 generate 缺失时。"""
    t = np.arange(n, dtype=float) / fs
    kind_l = kind.lower()
    if kind_l in ("sine", "sin", "tone"):
        return amp * np.sin(2.0 * math.pi * f0 * t)
    if kind_l in ("square", "sq"):
        x = np.sign(np.sin(2.0 * math.pi * f0 * t))
        return amp * x
    raise ValueError(f"unsupported kind: {kind}")


def main() -> int:
    fs = 96_000.0
    n = 8192
    f_set = 1_000.0
    amp = 0.8  # 峰值，相对 1.0 FS-peak

    # 优先调用 A 的 generate(cfg)，失败则回退（生成双通道以校验相位差）
    x = None
    delta_phi_deg = 30.0
    if SIG is not None and hasattr(SIG, "generate"):
        try:
            cfg = {"type": "sine", "N": n, "Fs": fs, "f0": f_set, "amp": amp,
                   "enable_ch2": True, "delta_phi_deg": delta_phi_deg}
            x = SIG.generate(cfg)  # type: ignore[attr-defined]
        except Exception:
            x = None
    if x is None:
        # 回退为单通道
        x = _fallback_generate("sine", fs=fs, n=n, amp=amp, f0=f_set).astype(np.float32)

    windows = ["hann", "rect", "hamming", "blackman"]
    print("[Worker-B Smoke] FFT/metrics 多窗口检查")
    print(f"Fs={fs:.1f} Hz, N={n}, f_set={f_set:.3f} Hz, amp={amp:.3f} FS-peak")

    overall_ok = True
    for win in windows:
        x1 = x[:,0] if (x.ndim == 2 and x.shape[1] >= 1) else x
        spec = compute_spectrum(x1, fs=fs, window=win, nfft=n)
        est = estimate_basic(x1, fs=fs, window=win)
        f_est = est["f_est"]
        bin_width = spec["meta"]["bin_width"]
        delta = abs(f_est - f_set)
        limit = 0.25 * bin_width
        a_rms_dbfs = float(to_dbfs(est["a_rms"]))

        status = "PASS" if delta <= limit else "FAIL"
        if status == "FAIL":
            overall_ok = False
        # 计算 THD / SNR
        from tools.simgen.metrics import estimate_thd, estimate_snr, estimate_phase_diff  # 延迟导入以复用本地修改
        thd = estimate_thd(x1, fs=fs, window=win, h_max=5)
        sn = estimate_snr(x1, fs=fs, window=win, exclude_dc=True, exclude_harmonics=True)
        thd_db = thd.get("thd_db", float("nan"))
        snr_db = sn.get("snr_db", float("nan"))
        sndr_db = sn.get("sndr_db", float("nan"))

        # 相位差（若为双通道）
        phase_info = ""
        if x.ndim == 2 and x.shape[1] == 2:
            ph = estimate_phase_diff(x[:,0], x[:,1], fs=fs, window=win)
            phase_info = f" | Δφ={ph:+7.3f}°"

        print(
            f"  - window={win:8s} | f_est={f_est:10.6f} Hz | Δf={delta:9.6f} Hz | "
            f"bin={bin_width:9.6f} Hz | A_rms(dBFS)={a_rms_dbfs:7.3f} | THD={thd_db:7.2f} dB | "
            f"SNR={snr_db:7.2f} dB / SNDR={sndr_db:7.2f} dB | {status}{phase_info}"
        )
        ws = est.get("warnings")
        if ws:
            print(f"    warnings={ws}")

    # 验证闭环：单音与方波样例，生成 verification.json
    from tools.simgen.validate import verify, save_verification_json, auto_tune
    from pathlib import Path

    gen_dir = Path(__file__).resolve().parents[1] / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)

    # 单音验证（双通道）
    tgt = {"f0": f_set, "a_rms_dbfs": float(to_dbfs(amp / np.sqrt(2.0))), "phase_deg": 30.0}
    rep_sine = verify(x1, fs=fs, window="hann", tolerances=None, y=(x[:,1] if x.ndim==2 and x.shape[1]==2 else None), targets=tgt)
    save_verification_json(rep_sine, gen_dir / "verification_sine.json")
    print(f"验证输出：{gen_dir / 'verification_sine.json'} | PASS={rep_sine['pass']}")

    # 尝试 auto_tune 一次（针对 f0/amp/相位差）
    cfg0 = {"type": "sine", "N": n, "Fs": fs, "f0": f_set + 3.0, "amp": amp*0.95, "enable_ch2": True, "delta_phi_deg": 27.0}
    cfg1, trace = auto_tune(cfg0, tolerances=None, max_iters=2, window="hann", snap_to_bin=True, bin_mode="nearest", return_trace=True)
    # 打印 auto_tune 迭代细节
    print("auto_tune 迭代：")
    for step in trace:
        acts = step.get("actions", [])
        rep = step.get("report", {})
        if acts:
            print("  * ", "; ".join(acts))
        else:
            print("  * 无参数调整（已满足容差）")
        est = rep.get("estimates", {})
        meta = rep.get("meta", {})
        print(f"    f_est={est.get('f_est'):.6f} Hz, a_rms_dbfs={est.get('a_rms_dbfs'):.3f} dBFS, bin_width={meta.get('bin_width'):.6f} Hz")

    x_tuned = SIG.generate(cfg1) if SIG and hasattr(SIG, "generate") else _fallback_generate("sine", fs=fs, n=n, amp=cfg1["amp"], f0=cfg1["f0"]).astype(np.float32)
    x1_tuned = x_tuned[:,0] if (isinstance(x_tuned, np.ndarray) and x_tuned.ndim==2 and x_tuned.shape[1]==2) else x_tuned
    rep_tuned = verify(x1_tuned, fs=fs, window="hann", tolerances=None,
                       y=(x_tuned[:,1] if isinstance(x_tuned, np.ndarray) and x_tuned.ndim==2 and x_tuned.shape[1]==2 else None),
                       targets=_targets_for_smoke(cfg1))
    save_verification_json(rep_tuned, gen_dir / "verification_sine_tuned.json")
    print(f"验证输出：{gen_dir / 'verification_sine_tuned.json'} | PASS={rep_tuned['pass']}")

    # 方波验证（占空比）
    cfg_sq = {"type": "square", "N": n, "Fs": fs, "f0": f_set, "amp": amp, "duty": 0.60}
    x_sq = SIG.generate(cfg_sq) if SIG and hasattr(SIG, "generate") else _fallback_generate("square", fs=fs, n=n, amp=amp, f0=f_set).astype(np.float32)
    rep_sq = verify(x_sq if x_sq.ndim==1 else x_sq[:,0], fs=fs, window="hann",
                    tolerances=None, targets={"f0": f_set, "duty_pct": 60.0, "a_rms_dbfs": float(to_dbfs(amp))})
    save_verification_json(rep_sq, gen_dir / "verification_square.json")
    print(f"验证输出：{gen_dir / 'verification_square.json'} | PASS={rep_sq['pass']}")

    if overall_ok and rep_sine["pass"] and rep_sq["pass"] and rep_tuned["pass"]:
        print("总结：频率/幅值/相位/占空比 验证全部 PASS；auto_tune 有效收敛。")
        return 0
    else:
        print("总结：验证存在未通过项，请参考建议修正。")
        return 1


def _targets_for_smoke(cfg: dict) -> dict:
    """根据 cfg 构造目标字典（供冒烟验证）。"""
    tgt = {"f0": float(cfg.get("f0", 0.0)), "a_rms_dbfs": float(to_dbfs(float(cfg.get("amp", 1.0)) / np.sqrt(2.0)))}
    if bool(cfg.get("enable_ch2", False)) and ("delta_phi_deg" in cfg):
        tgt["phase_deg"] = float(cfg["delta_phi_deg"])
    if str(cfg.get("type","")) == "square" and ("duty" in cfg):
        tgt["duty_pct"] = float(cfg["duty"]) * 100.0
    return tgt


if __name__ == "__main__":
    sys.exit(main())
