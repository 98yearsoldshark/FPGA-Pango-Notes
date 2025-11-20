"""
validate.py（中文注释）

验证闭环与自整定：
- verify(x[, y], fs, window, tolerances) -> dict：
  - 计算基础指标/THD/SNR/相位差，与目标值对比，输出误差、容差与 PASS/FAIL 以及建议。
- auto_tune(cfg, tolerances, max_iters=2) -> cfg'：
  - 针对幅值/频率/占空比/相位差进行1–2次迭代修正，返回更新后的 cfg。

容差默认（建议）：
- 频率：|f_est − f0| ≤ 0.25·Δf（Δf=Fs/N）；
- 幅值：≤ max(0.5 dB, 1 LSB 等效)，若未知位宽则 0.5 dB；
- THD：≤ 0.5 dB；
- SNR：≤ 1 dB；
- 相位差：≤ 1°。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
import math
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .metrics import estimate_basic, estimate_thd, estimate_snr, estimate_phase_diff
from .fft import to_dbfs


def _default_tolerances() -> Dict[str, Any]:
    return {
        "f_bin_factor": 0.25,  # 频率容差倍数 * bin_width
        "a_dbfs_abs": 0.5,     # 幅值容差（dBFS）
        "thd_db_abs": 0.5,     # THD 容差（dB）
        "snr_db_abs": 1.0,     # SNR/SNDR 容差（dB）
        "duty_pct_abs": 1.0,   # 占空比容差（%）
        "phase_deg_abs": 1.0,  # 相位差（度）
    }


def _targets_from_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    tgt: Dict[str, Any] = {}
    typ = str(cfg.get("type", "")).lower()
    if "f0" in cfg:
        tgt["f0"] = float(cfg["f0"])
    if "amp" in cfg:
        # 以 RMS（dBFS）来比较更稳健
        a_rms = float(cfg["amp"]) / np.sqrt(2.0)
        tgt["a_rms_dbfs"] = float(to_dbfs(a_rms))
    if typ == "square" and ("duty" in cfg):
        tgt["duty_pct"] = float(cfg["duty"]) * 100.0
    if bool(cfg.get("enable_ch2", False)) and ("delta_phi_deg" in cfg):
        tgt["phase_deg"] = float(cfg.get("delta_phi_deg", 0.0))
    # 可选目标：thd_db/snr_db，由调用方指定
    return tgt


def verify(
    x: np.ndarray,
    fs: float,
    window: str,
    tolerances: Optional[Dict[str, Any]] = None,
    y: Optional[np.ndarray] = None,
    targets: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """验证闭环：与目标对比并输出报告 dict。

    参数
    - x: CH1 数据（量化前浮点）。
    - y: 可选 CH2 数据（若用于相位差）。
    - fs/window: 采样率与窗口名。
    - tolerances: 容差配置，可留空走默认；支持键见 _default_tolerances()。
    - targets: 目标字典，可包含 f0, a_rms_dbfs, duty_pct, phase_deg, thd_db, snr_db。
    返回
    - dict：包含 estimates/targets/errors/tolerances，per-metric PASS，overall PASS 与建议。
    """
    tol = {**_default_tolerances(), **(tolerances or {})}

    # 估计
    eb = estimate_basic(x, fs=fs, window=window)
    from .metrics import compute_spectrum as _cs
    spec = _cs(x, fs=fs, window=window, nfft=len(x))
    meta = spec["meta"]
    bin_width = float(meta["bin_width"])

    thd = estimate_thd(x, fs=fs, window=window)
    sn = estimate_snr(x, fs=fs, window=window)
    phase_deg = None
    if y is not None:
        phase_deg = float(estimate_phase_diff(x, y, fs=fs, window=window))

    est = {
        "f_est": float(eb["f_est"]),
        "a_rms_dbfs": float(eb["a_rms_dbfs"]),
        "duty_pct": None if eb.get("duty") is None else float(eb.get("duty")),
        "phase_deg": phase_deg,
        "thd_db": float(thd.get("thd_db", np.nan)),
        "snr_db": float(sn.get("snr_db", np.nan)),
        "sndr_db": float(sn.get("sndr_db", np.nan)),
        "bin_width": bin_width,
    }

    # 组装报告元信息（window/nfft/cg/参数）
    kaiser_beta = None
    wname = str(meta.get("window", window))
    m = re.search(r"kaiser\s*[:\(]?\s*([0-9]+(?:\.[0-9]+)?)", wname.lower())
    if m:
        try:
            kaiser_beta = float(m.group(1))
        except Exception:
            kaiser_beta = None
    report_meta = {
        "fs": float(fs),
        "nfft": int(meta.get("nfft", len(x))),
        "bin_width": float(bin_width),
        "window": wname,
        "coherent_gain": float(meta.get("cg", float("nan"))),
        "kaiser_beta": kaiser_beta,
    }

    # 目标
    tgt = dict(targets or {})

    # 误差与判定
    details: Dict[str, Any] = {}
    suggestions: list[str] = []
    overall_pass = True

    if "f0" in tgt:
        err = abs(est["f_est"] - float(tgt["f0"]))
        thr = float(tol["f_bin_factor"]) * bin_width
        ok = err <= thr
        overall_pass &= ok
        details["frequency"] = {"estimate": est["f_est"], "target": tgt["f0"], "error": err, "tolerance": thr, "pass": ok}
        if not ok:
            # 计算建议的 N（向上取 2 的幂）
            need_n = int(math.ceil(float(tol["f_bin_factor"]) * float(fs) / max(err, 1e-12)))
            pow2 = 1 << (need_n - 1).bit_length()
            suggestions.append(f"增大 N 至 ≥ {pow2}（当前 {report_meta['nfft']}），或启用整bin（auto_tune snap_to_bin）。")

    if "a_rms_dbfs" in tgt:
        err = abs(est["a_rms_dbfs"] - float(tgt["a_rms_dbfs"]))
        thr = float(tol["a_dbfs_abs"]) 
        ok = err <= thr
        overall_pass &= ok
        details["amplitude"] = {"estimate": est["a_rms_dbfs"], "target": tgt["a_rms_dbfs"], "error": err, "tolerance": thr, "pass": ok}
        if not ok:
            suggestions.append("使用 auto_tune 调整幅值（或换用黑曼/凯泽窗降低泄漏），并校核 dBFS 基准一致性。")

    if (est["duty_pct"] is not None) and ("duty_pct" in tgt):
        err = abs(est["duty_pct"] - float(tgt["duty_pct"]))
        thr = float(tol["duty_pct_abs"])
        ok = err <= thr
        overall_pass &= ok
        details["duty"] = {"estimate": est["duty_pct"], "target": tgt["duty_pct"], "error": err, "tolerance": thr, "pass": ok}
        if not ok:
            suggestions.append("基于中点阈值的占空比估计偏差，可用 auto_tune 修正 duty。")

    if (est["phase_deg"] is not None) and ("phase_deg" in tgt):
        err = abs(est["phase_deg"] - float(tgt["phase_deg"]))
        thr = float(tol["phase_deg_abs"])
        ok = err <= thr
        overall_pass &= ok
        details["phase"] = {"estimate": est["phase_deg"], "target": tgt["phase_deg"], "error": err, "tolerance": thr, "pass": ok}
        if not ok:
            suggestions.append("使用 auto_tune 直接调整 CH2.phase_deg；或提高 N/选用更强窗。")

    if "thd_db" in tgt:
        err = abs(est["thd_db"] - float(tgt["thd_db"]))
        thr = float(tol["thd_db_abs"])
        ok = err <= thr
        overall_pass &= ok
        details["thd"] = {"estimate": est["thd_db"], "target": tgt["thd_db"], "error": err, "tolerance": thr, "pass": ok}

    if "snr_db" in tgt:
        err = abs(est["snr_db"] - float(tgt["snr_db"]))
        thr = float(tol["snr_db_abs"])
        ok = err <= thr
        overall_pass &= ok
        details["snr"] = {"estimate": est["snr_db"], "target": tgt["snr_db"], "error": err, "tolerance": thr, "pass": ok}

    return {
        "estimates": est,
        "targets": tgt,
        "tolerances": tol,
        "details": details,
        "pass": overall_pass,
        "meta": report_meta,
        "suggestions": suggestions,
    }


def auto_tune(
    cfg: Dict[str, Any],
    tolerances: Optional[Dict[str, Any]] = None,
    max_iters: int = 2,
    window: str = "hann",
    snap_to_bin: bool = False,
    bin_mode: str = "nearest",
    return_trace: bool = False,
) -> Dict[str, Any] | Tuple[Dict[str, Any], list]:
    """按幅值/频率/占空比/相位差进行迭代修正，返回更新 cfg。
    要求 cfg 至少包含：{"type","N","Fs","f0","amp"}，若调相位需包含 enable_ch2/delta_phi_deg。
    """
    from .signals import generate

    tol = {**_default_tolerances(), **(tolerances or {})}
    out = dict(cfg)
    trace: list = []

    for it in range(max(1, max_iters)):
        x = generate(out)
        y = None
        if isinstance(x, np.ndarray) and x.ndim == 2 and x.shape[1] == 2:
            y = x[:, 1]
            x = x[:, 0]
        rep = verify(x, fs=float(out["Fs"]), window=window, tolerances=tol, y=y, targets=_targets_from_cfg(out))
        actions: list[str] = []

        # 幅值（基于 RMS）：目标来自 cfg.amp（峰值） -> 换算为 RMS dBFS
        if "a_rms_dbfs" in rep["targets"]:
            est_db = float(rep["estimates"]["a_rms_dbfs"])
            tgt_db = float(rep["targets"]["a_rms_dbfs"])
            if abs(est_db - tgt_db) > tol["a_dbfs_abs"]:
                # 估计 A_pk ≈ sqrt(2) * A_rms；按比例修正 amp
                a_rms_est = 10.0 ** (est_db / 20.0)
                a_pk_est = float(np.sqrt(2.0) * a_rms_est)
                a_pk_tgt = float(out.get("amp", 1.0))
                if a_pk_est > 1e-12:
                    new_amp = float(np.clip(a_pk_tgt * (a_pk_tgt / a_pk_est), 1e-6, 1.0))
                    if not math.isclose(new_amp, a_pk_tgt, rel_tol=1e-6, abs_tol=1e-9):
                        out["amp"] = new_amp
                        actions.append(f"amp: {a_pk_tgt:.6f} -> {new_amp:.6f}")

        # 频率：直接用差值修正
        if "f0" in rep["targets"]:
            ferr = float(rep["estimates"]["f_est"] - rep["targets"]["f0"])
            if abs(ferr) > tol["f_bin_factor"] * rep["estimates"]["bin_width"]:
                if snap_to_bin:
                    fs_val = float(out["Fs"])
                    n = int(out["N"]) if "N" in out else len(x)
                    bin_w = fs_val / n
                    k = float(out["f0"]) / bin_w
                    if bin_mode == "floor":
                        k_new = math.floor(k + 1e-12)
                    elif bin_mode == "ceil":
                        k_new = math.ceil(k - 1e-12)
                    else:
                        k_new = round(k)
                    new_f0 = k_new * bin_w
                    actions.append(f"f0(bin): {out['f0']:.6f} -> {new_f0:.6f} (k={k_new})")
                    out["f0"] = float(new_f0)
                else:
                    new_f0 = float(out["f0"]) - ferr
                    actions.append(f"f0: {out['f0']:.6f} -> {new_f0:.6f}")
                    out["f0"] = new_f0

        # 占空比（方波）
        if out.get("type", "").lower() == "square" and (rep["targets"].get("duty_pct") is not None):
            d_est = rep["estimates"].get("duty_pct")
            if d_est is not None:
                derr = float(d_est - rep["targets"]["duty_pct"])  # 单位：百分比
                if abs(derr) > tol["duty_pct_abs"]:
                    old_d = float(out.get("duty", 0.5))
                    new_d = float(np.clip(old_d - derr / 100.0, 1e-6, 1.0 - 1e-6))
                    out["duty"] = new_d
                    actions.append(f"duty: {old_d:.6f} -> {new_d:.6f}")

        # 相位差（若双通道）
        if bool(out.get("enable_ch2", False)) and ("phase_deg" in rep["targets"]):
            ph_est = rep["estimates"].get("phase_deg")
            if ph_est is not None:
                perr = float(ph_est - rep["targets"]["phase_deg"])  # 单位：度
                if abs(perr) > tol["phase_deg_abs"]:
                    old_ph = float(out.get("delta_phi_deg", 0.0))
                    new_ph = old_ph - perr
                    out["delta_phi_deg"] = new_ph
                    actions.append(f"delta_phi_deg: {old_ph:.6f} -> {new_ph:.6f}")

        trace.append({"iter": it, "actions": actions, "report": rep})
    if return_trace:
        return out, trace
    return out


def save_verification_json(report: Dict[str, Any], path: Path) -> None:
    """保存验证报告为 JSON，并内联标准化频谱 meta。

    确保 report["meta"] 至少包含：
      - fs, nfft, bin_width, window, coherent_gain(cg), kaiser_beta
    若缺失则回填 None；bin_width 可从 estimates.bin_width 回填。
    """
    # 规范化 meta
    meta = dict(report.get("meta", {}))
    # 回填 bin_width（若 estimates 中存在）
    if ("bin_width" not in meta) and isinstance(report.get("estimates"), dict):
        bw = report["estimates"].get("bin_width") or report["estimates"].get("bin_width")
        if bw is not None:
            meta["bin_width"] = float(bw)

    # 统一键集合
    for key in ("fs", "nfft", "bin_width", "window", "coherent_gain", "kaiser_beta"):
        meta.setdefault(key, None)

    # 兼容 cg 命名
    if meta.get("coherent_gain") is None and ("cg" in meta):
        meta["coherent_gain"] = meta.get("cg")

    report["meta"] = meta

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


# --------- UI 辅助（helpers）---------

def to_targets(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """从生成配置构造 targets（UI/调用方便捷对齐）。"""
    return _targets_from_cfg(cfg)


def from_cfg(**kwargs) -> Dict[str, Any]:
    """规范化生成配置（用于 UI 拼装 generate 所需字段）。
    支持参数：type, N, Fs, f0, amp, duty, enable_ch2, delta_phi_deg, delta_amp_db, delta_amp_ratio。
    """
    cfg: Dict[str, Any] = {}
    for k in ("type","N","Fs","f0","amp","duty","enable_ch2","delta_phi_deg","delta_amp_db","delta_amp_ratio"):
        if k in kwargs and kwargs[k] is not None:
            cfg[k] = kwargs[k]
    return cfg
