"""
最简交互UI（Worker C 交付）

冒烟说明：
  启动命令：
    streamlit run tools/simgen/ui_app.py

依赖（常见）：
  pip install streamlit numpy plotly

功能范围（最简版，经“只用A/B接口”重构）：
- 左侧参数：Fs, N, bits, wave type, f0, amp, duty, window（窗口先 rect/hann）。
- 右侧绘图：时域/频谱切换（Plotly）。
- 指标卡：f_est、A_rms、A_rms(dBFS)（均调用B接口）。
- 导出：.mem/.npy/.csv 保存至 tools/generated/（使用 A 的 quantize 与 export 模块，带 signed 开关）。
- 导入：tools.simgen.io.read_wav/read_csv 为占位，暂不开放UI入口。

注意：.mem 导出使用 A 的 quantize.map_to_adc 量化后的整数数组（两补编码/按位宽）。
"""

# 确保项目根目录在 sys.path（便于 streamlit 直接运行本文件）
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
if str(_root) not in _sys.path:
    _sys.path.insert(0, str(_root))

from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit as st
import plotly.graph_objects as go

from tools.simgen.export import save_mem, save_npy, save_csv, save_mem_interleaved
from tools.simgen.io import read_wav, read_csv  # noqa: F401  # 占位，未来扩展
from tools.simgen.signals import generate
from tools.simgen.quantize import map_to_adc
from tools.simgen.metrics import (
    compute_spectrum,
    estimate_basic,
    estimate_phase_diff,
    estimate_thd,
    estimate_snr,
    supported_windows,
)


def _plot_time(y: np.ndarray, fs: float) -> go.Figure:
    n = len(y)
    t = np.arange(n) / fs
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=y, mode="lines", name="time"))
    fig.update_layout(
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="Time (s)",
        yaxis_title="Amplitude (FS=1)",
    )
    return fig

def _plot_spectrum_with_b(y: np.ndarray, fs: float, window_name: str, use_dbfs: bool = False) -> go.Figure:
    spec = compute_spectrum(y, fs=float(fs), window=window_name)
    freq = spec["freqs"]
    mag = spec["mag_dbfs"] if use_dbfs else spec["mag_lin"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=freq, y=mag, mode="lines", name="|X(f)|"))
    fig.update_layout(
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="Frequency (Hz)",
        yaxis_title=("Amplitude (dBFS)" if use_dbfs else "Amplitude (approx)"),
    )
    return fig


# ----------------------------- UI ------------------------------------------


st.set_page_config(page_title="simgen - minimal UI (A/B)", layout="wide")
st.title("仿真信号交互生成（最简版）")

# 预设加载（tools/examples/presets/*.yaml）
from pathlib import Path as _Path
_preset_dir = _Path(__file__).resolve().parents[1] / "examples" / "presets"
_preset_dir.mkdir(parents=True, exist_ok=True)
_preset_files = sorted([p for p in _preset_dir.glob("*.yaml")])
col_p1, col_p2, col_p3 = st.columns([2, 2, 1])
with col_p1:
    sel_preset = st.selectbox(
        "加载预设 (tools/examples/presets)",
        options=["<不使用预设>"] + [p.name for p in _preset_files],
        index=0,
    )
with col_p2:
    st.write("")
    st.write("")
    apply_preset = st.button("载入预设到参数栏")
with col_p3:
    st.write("")
    st.write("")
    if st.button("刷新预设列表"):
        st.experimental_rerun()

if apply_preset and sel_preset != "<不使用预设>":
    try:
        import yaml  # type: ignore
        p = _preset_dir / sel_preset
        cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        # 解析 window/kaiser
        w = str(cfg.get("window", cfg.get("Window", "hann")))
        if w.lower().startswith("kaiser"):
            st.session_state["window_base"] = "kaiser"
            import re
            m = re.search(r"([0-9]+(?:\.[0-9]+)?)", w)
            st.session_state["kaiser_beta"] = float(m.group(1)) if m else 14.0
        else:
            st.session_state["window_base"] = w
        # 基本参数
        st.session_state["fs"] = float(cfg.get("Fs", cfg.get("fs", st.session_state.get("fs", 100_000.0))))
        st.session_state["n"] = int(cfg.get("N", cfg.get("n", st.session_state.get("n", 4096))))
        st.session_state["bits"] = int(cfg.get("bits", st.session_state.get("bits", 8)))
        st.session_state["wave"] = str(cfg.get("type", cfg.get("wave", st.session_state.get("wave", "sine"))))
        st.session_state["f0"] = float(cfg.get("f0", st.session_state.get("f0", 1000.0)))
        st.session_state["amp"] = float(cfg.get("amp", st.session_state.get("amp", 0.5)))
        st.session_state["duty"] = float(cfg.get("duty", st.session_state.get("duty", 0.5)))
        st.session_state["seed"] = int(cfg.get("seed", st.session_state.get("seed", 0)))
        # 双通道
        st.session_state["enable_ch2"] = bool(cfg.get("enable_ch2", False))
        st.session_state["delta_phi"] = float(cfg.get("delta_phi_deg", cfg.get("delta_phi", 0.0)))
        st.session_state["delta_amp_db"] = float(cfg.get("delta_amp_db", 0.0))
        st.experimental_rerun()
    except Exception as e:
        st.warning(f"预设加载失败：{e}")

with st.sidebar:
    st.header("参数")
    st.markdown("Fs (Hz) <span style='color:#888'>（采样率）</span>", unsafe_allow_html=True)
    fs = st.number_input("", min_value=100.0, max_value=1e9, value=float(st.session_state.get("fs", 100_000.0)), step=1000.0, format="%f", key="fs", label_visibility="collapsed")
    st.markdown("N (samples) <span style='color:#888'>（样本数）</span>", unsafe_allow_html=True)
    n = st.number_input("", min_value=256, max_value=1_048_576, value=int(st.session_state.get("n", 4096)), step=256, key="n", label_visibility="collapsed")
    st.markdown("bits <span style='color:#888'>（位宽）</span>", unsafe_allow_html=True)
    bits = st.selectbox("", options=[8, 10, 12, 14, 16], index=0, key="bits", label_visibility="collapsed")
    st.markdown("wave type <span style='color:#888'>（波形类型：正弦/方波/三角/锯齿）</span>", unsafe_allow_html=True)
    wave = st.selectbox("", options=["sine", "square", "triangle", "sawtooth"], index=0, key="wave", label_visibility="collapsed")
    st.markdown("f0 (Hz) <span style='color:#888'>（基波频率）</span>", unsafe_allow_html=True)
    f0 = st.number_input("", min_value=0.0, max_value=fs/2.0, value=float(st.session_state.get("f0", 1000.0)), step=10.0, format="%f", key="f0", label_visibility="collapsed")
    st.markdown("amp (FS=1) <span style='color:#888'>（幅度，相对满量程）</span>", unsafe_allow_html=True)
    amp = st.slider("", min_value=0.0, max_value=0.99, value=float(st.session_state.get("amp", 0.5)), step=0.01, key="amp", label_visibility="collapsed")
    st.markdown("duty (square) <span style='color:#888'>（占空比/方波）</span>", unsafe_allow_html=True)
    duty = st.slider("", min_value=0.01, max_value=0.99, value=float(st.session_state.get("duty", 0.5)), step=0.01, key="duty", label_visibility="collapsed")
    st.markdown("window <span style='color:#888'>（窗函数：rect/hann/hamming/blackman/kaiser）</span>", unsafe_allow_html=True)
    window_base = st.selectbox("", options=supported_windows(), index=0, key="window_base", label_visibility="collapsed")
    kaiser_beta = None
    if window_base.lower().startswith("kaiser"):
        st.markdown("Kaiser beta <span style='color:#888'>（Kaiser窗β，越大旁瓣越低）</span>", unsafe_allow_html=True)
        kaiser_beta = st.number_input("", min_value=0.0, max_value=100.0, value=float(st.session_state.get("kaiser_beta", 14.0)), step=0.5, key="kaiser_beta", label_visibility="collapsed")
    st.markdown("Enable CH2 <span style='color:#888'>（启用第二通道）</span>", unsafe_allow_html=True)
    enable_ch2 = st.checkbox("", value=bool(st.session_state.get("enable_ch2", False)), key="enable_ch2", label_visibility="collapsed")
    st.markdown("Δφ (deg) <span style='color:#888'>（两通道相位差）</span>", unsafe_allow_html=True)
    delta_phi = st.slider("", min_value=-180.0, max_value=180.0, value=float(st.session_state.get("delta_phi", 0.0)), step=0.1, key="delta_phi", label_visibility="collapsed")
    st.markdown("Δamp (dB) <span style='color:#888'>（两通道幅度差）</span>", unsafe_allow_html=True)
    delta_amp_db = st.slider("", min_value=-40.0, max_value=40.0, value=float(st.session_state.get("delta_amp_db", 0.0)), step=0.1, key="delta_amp_db", label_visibility="collapsed")
    st.markdown("plot <span style='color:#888'>（绘图模式：时域/频谱）</span>", unsafe_allow_html=True)
    plot_mode = st.radio("", options=["time", "spectrum"], index=0, horizontal=True, label_visibility="collapsed")
    st.markdown("display <span style='color:#888'>（显示通道：CH1/CH2/叠加）</span>", unsafe_allow_html=True)
    disp = st.radio("", options=["CH1", "CH2", "Overlay"], index=0, horizontal=True, label_visibility="collapsed")
    st.markdown("amplitude unit <span style='color:#888'>（幅度单位：linear/dBFS）</span>", unsafe_allow_html=True)
    amp_unit = st.radio("", options=["linear", "dBFS"], index=0, horizontal=True, label_visibility="collapsed")
    st.markdown("seed (optional) <span style='color:#888'>（随机种子/复现）</span>", unsafe_allow_html=True)
    seed = st.number_input("", min_value=0, max_value=2**31-1, value=int(st.session_state.get("seed", 0)), step=1, format="%d", key="seed", label_visibility="collapsed")
    st.divider()
    mode = st.radio("模式", options=["生成模式", "导入模式"], index=0)


tabs = st.tabs(["生成模式", "导入模式"])

with tabs[0]:
    # 仅通过A/B接口生成与计算（CH1 + 可选CH2）
    cfg_gen = {
        "type": str(wave),
        "Fs": float(fs),
        "N": int(n),
        "f0": float(f0),
        "amp": float(amp),
        "duty": float(duty),
        "seed": int(seed),
        "enable_ch2": bool(enable_ch2),
        "delta_phi_deg": float(delta_phi),
        "delta_amp_db": float(delta_amp_db),
    }
    y = generate(cfg_gen)
    if y.ndim == 2 and y.shape[1] == 2:
        y1, y2 = y[:, 0], y[:, 1]
    else:
        y1, y2 = y, None
    eff_window = window_base if (window_base != "kaiser" or kaiser_beta is None) else f"kaiser:{kaiser_beta}"
    mb1 = estimate_basic(y1, fs=float(fs), window=eff_window)
    mb2 = estimate_basic(y2, fs=float(fs), window=eff_window) if y2 is not None else None
    delta_phi_est = None
    if y2 is not None:
        try:
            delta_phi_est = estimate_phase_diff(y1, y2, fs=float(fs), window=eff_window, f_hint=mb1.get("f_est", None))
        except Exception as e:
            st.warning(f"相位估计失败：{e}")
            delta_phi_est = None


    # Layout: left metrics + export, right plot
    col_left, col_right = st.columns([1, 2])
    with col_left:
        st.subheader("指标 / Metrics")
        st.caption("CH1 / 通道1")
        st.metric(label="f_est (Hz)（频率估计）", value=f"{mb1['f_est']:.3f}")
        st.metric(label="A_rms (FS)（均方根/相对FS）", value=f"{mb1['a_rms']:.6f}")
        st.metric(label="A_rms (dBFS)（相对满量程）", value=f"{mb1['a_rms_dbfs']:.2f}")
        if mb2 is not None:
            st.caption("CH2 / 通道2")
            st.metric(label="f_est (Hz)（频率估计）", value=f"{mb2['f_est']:.3f}")
            st.metric(label="A_rms (FS)（均方根/相对FS）", value=f"{mb2['a_rms']:.6f}")
            st.metric(label="A_rms (dBFS)（相对满量程）", value=f"{mb2['a_rms_dbfs']:.2f}")
            if delta_phi_est is not None:
                st.metric(label="Δφ_est (deg)（相位差估计）", value=f"{delta_phi_est:.2f}")

        st.subheader("导出")
        default_dir = Path(__file__).resolve().parents[1] / "generated"
        default_dir.mkdir(parents=True, exist_ok=True)
        prefix = st.text_input("文件前缀", value="simgen")
        sel_formats = st.multiselect("格式", ["mem", "npy", "csv"], default=["mem", "npy", "csv"])
        signed = st.checkbox("signed（两补编码）", value=True)
        interleaved = st.checkbox("导出交织 .mem（CH1/CH2 交替）", value=False)
        if st.button("导出到 tools/generated/"):
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            base = f"{prefix}_Fs{int(fs)}_N{int(n)}_bits{int(bits)}_{ts}"
            q1 = map_to_adc(y1, bits=int(bits), signed=signed)
            q2 = map_to_adc(y2, bits=int(bits), signed=signed) if y2 is not None else None
            saved = []
            if "mem" in sel_formats:
                p1 = default_dir / f"{base}_CH1.mem"
                save_mem(q1, p1, bits=int(bits), signed=signed)
                saved.append(str(p1))
                if q2 is not None:
                    p2 = default_dir / f"{base}_CH2.mem"
                    save_mem(q2, p2, bits=int(bits), signed=signed)
                    saved.append(str(p2))
                    if interleaved:
                        pi = default_dir / f"{base}_interleaved.mem"
                        save_mem_interleaved(q1, q2, pi, bits=int(bits), signed=signed)
                        saved.append(str(pi))
            if "npy" in sel_formats:
                p1 = default_dir / f"{base}_CH1.npy"
                save_npy(q1, p1)
                saved.append(str(p1))
                if q2 is not None:
                    p2 = default_dir / f"{base}_CH2.npy"
                    save_npy(q2, p2)
                    saved.append(str(p2))
            if "csv" in sel_formats:
                p1 = default_dir / f"{base}_CH1.csv"
                save_csv(q1, p1)
                saved.append(str(p1))
                if q2 is not None:
                    p2 = default_dir / f"{base}_CH2.csv"
                    save_csv(q2, p2)
                    saved.append(str(p2))

            # 元数据导出：metrics.json + config.yaml
            import json
            # 计算 THD/SNR 与 Δf
            sp1 = compute_spectrum(y1, fs=float(fs), window=eff_window)
            bin_width = float(sp1["meta"]["bin_width"])
            thd1 = estimate_thd(y1, fs=float(fs), window=eff_window)
            sn1 = estimate_snr(y1, fs=float(fs), window=eff_window)
            thd2 = estimate_thd(y2, fs=float(fs), window=eff_window) if y2 is not None else None
            sn2 = estimate_snr(y2, fs=float(fs), window=eff_window) if y2 is not None else None
            metrics = {
                "fs": float(fs),
                "n": int(n),
                "window": str(eff_window),
                "bin_width": bin_width,
                "delta_phi_est_deg": delta_phi_est,
                "ch1": {"basic": mb1, "thd": thd1, "snr": sn1},
                "ch2": ({"basic": mb2, "thd": thd2, "snr": sn2} if mb2 is not None else None),
            }
            mp = default_dir / f"{base}_metrics.json"
            with mp.open("w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2, ensure_ascii=False)
            saved.append(str(mp))

            config = {
                "timestamp": ts,
                "fs": float(fs),
                "n": int(n),
                "bits": int(bits),
                "signed": bool(signed),
                "wave": str(wave),
                "f0": float(f0),
                "amp_ch1": float(amp),
                "duty": float(duty),
                "window": str(eff_window),
                "enable_ch2": bool(enable_ch2),
                "delta_phi_deg": float(delta_phi),
                "delta_amp_db": float(delta_amp_db),
                "amp_ch2": (float(amp) * (10.0 ** (delta_amp_db / 20.0))) if (y2 is not None) else None,
                "seed": int(seed),
            }
            yp = default_dir / f"{base}_config.yaml"
            try:
                import yaml  # type: ignore
                with yp.open("w", encoding="utf-8") as f:
                    yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)
            except Exception:
                with yp.open("w", encoding="utf-8") as f:
                    for k, v in config.items():
                        f.write(f"{k}: {v}\n")
            saved.append(str(yp))

            if saved:
                st.success("已导出:\n" + "\n".join(saved))

    with col_right:
        st.subheader("绘图")
        if plot_mode == "time":
            if (disp == "CH1") or (y2 is None):
                fig = _plot_time(y1, fs=float(fs))
            elif disp == "CH2":
                fig = _plot_time(y2, fs=float(fs))
            else:
                fig = go.Figure()
                t = np.arange(int(n)) / float(fs)
                fig.add_trace(go.Scatter(x=t, y=y1, mode="lines", name="CH1"))
                fig.add_trace(go.Scatter(x=t, y=y2, mode="lines", name="CH2"))
                fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Time (s)", yaxis_title="Amplitude (FS=1)")
        else:
            use_dbfs = (amp_unit == "dBFS")
            if (disp == "CH1") or (y2 is None):
                fig = _plot_spectrum_with_b(y1, fs=float(fs), window_name=eff_window, use_dbfs=use_dbfs)
            elif disp == "CH2":
                fig = _plot_spectrum_with_b(y2, fs=float(fs), window_name=eff_window, use_dbfs=use_dbfs)
            else:
                fig = go.Figure()
                try:
                    s1 = compute_spectrum(y1, fs=float(fs), window=eff_window)
                    y1mag = s1["mag_dbfs"] if use_dbfs else s1["mag_lin"]
                    fig.add_trace(go.Scatter(x=s1["freqs"], y=y1mag, mode="lines", name="CH1"))
                except Exception as e:
                    st.warning(f"CH1 频谱计算失败：{e}")
                try:
                    if y2 is not None:
                        s2 = compute_spectrum(y2, fs=float(fs), window=eff_window)
                        y2mag = s2["mag_dbfs"] if use_dbfs else s2["mag_lin"]
                        fig.add_trace(go.Scatter(x=s2["freqs"], y=y2mag, mode="lines", name="CH2"))
                except Exception as e:
                    st.warning(f"CH2 频谱计算失败：{e}")
                fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Frequency (Hz)", yaxis_title=("Amplitude (dBFS)" if use_dbfs else "Amplitude (approx)"))
        st.plotly_chart(fig, use_container_width=True)

    # 一键验证与自整定（生成模式）
    st.subheader("验证与自整定（生成模式）")
    if st.button("执行验证并导出 verification.json"):
        from tools.simgen.validate import verify as _verify, auto_tune as _auto_tune
        tol = {"f_bin_factor": 0.25, "a_dbfs_abs": 0.5, "phase_deg_abs": 1.0}
        targets = {"f0": float(f0), "a_rms_dbfs": float(mb1["a_rms_dbfs"]) if amp <= 0 else float(mb1["a_rms_dbfs"])}
        if y2 is not None and delta_phi is not None:
            targets["phase_deg"] = float(delta_phi)
        rep = _verify(y1, fs=float(fs), window=eff_window, y=y2, tolerances=tol, targets=targets)
        overall = rep.get("pass", False)
        if overall:
            st.success("验证结果：通过（PASS）")
        else:
            st.error("验证结果：未通过（FAIL）")

        tuned = _auto_tune({
            "type": str(wave), "Fs": float(fs), "N": int(n), "f0": float(f0), "amp": float(amp),
            "duty": float(duty), "enable_ch2": bool(enable_ch2), "delta_phi_deg": float(delta_phi),
        }, tolerances=tol, max_iters=1, window=eff_window)
        st.caption("自整定建议（预估参数）：")
        st.json(tuned)

        # 写入 verification.json
        default_dir = Path(__file__).resolve().parents[1] / "generated"
        default_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = f"verify_Fs{int(fs)}_N{int(n)}_bits{int(bits)}_{ts}"
        vp = default_dir / f"{base}_verification.json"
        import json
        with vp.open("w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2, ensure_ascii=False)
        st.info(f"verification.json 已写入：{vp}")

with tabs[1]:
    st.subheader("导入数据与验证")
    from tools.simgen.io import read_wav as _read_wav, read_csv as _read_csv, resample_to as _resample_to
    # 文件路径输入（本地路径）
    in_path = st.text_input("输入文件路径（.wav/.csv）", value="")
    in_fs_override = st.number_input("CSV Fs 覆盖(Hz，可选)", min_value=0.0, max_value=1e9, value=0.0, step=100.0, format="%f")
    do_resample = st.checkbox("重采样到侧栏 Fs/N", value=True)
    normalize_amp = st.checkbox("归一化幅度到FS（按max|x|）", value=False)
    crop_enable = st.checkbox("截取区段", value=False)
    x1 = None
    x2 = None
    fs_in = None
    if st.button("加载文件") and in_path:
        try:
            if in_path.lower().endswith(".wav"):
                res = _read_wav(in_path)
            elif in_path.lower().endswith(".csv"):
                res = _read_csv(in_path, fs=(float(in_fs_override) if in_fs_override > 0 else None))
            else:
                st.error("仅支持 .wav/.csv")
                res = None
            if res is not None:
                fs_in = float(res["fs"]) if "fs" in res else None
                data = np.asarray(res["samples"], dtype=float)
                if normalize_amp:
                    m = float(np.max(np.abs(data)))
                    if m > 0:
                        data = data / m
                if data.ndim == 1:
                    data = data[:, None]
                if do_resample and fs_in is not None:
                    data, _ = _resample_to(data, fs_src=fs_in, fs_dst=float(fs), n_dst=int(n))
                    fs_in = float(fs)
                if crop_enable:
                    start = st.number_input("起始样本", min_value=0, max_value=max(0, data.shape[0] - 1), value=0, step=1)
                    length = st.number_input("截取长度", min_value=1, max_value=data.shape[0], value=min(int(n), data.shape[0]), step=1)
                    end = int(min(int(start) + int(length), data.shape[0]))
                    data = data[int(start):end, :]
                x1 = data[:, 0]
                if data.shape[1] >= 2:
                    x2 = data[:, 1]
        except Exception as e:
            st.error(f"加载失败：{e}")

    # 计算与显示
    if x1 is not None:
        effw_imp = window_base if (window_base != "kaiser" or kaiser_beta is None) else f"kaiser:{kaiser_beta}"
        eb1 = estimate_basic(x1, fs=float(fs if do_resample and fs_in else (fs_in or fs)), window=effw_imp)
        st.caption("导入-CH1 基本指标")
        st.write({k: (float(v) if isinstance(v, (int, float)) else v) for k, v in eb1.items() if k != "meta"})
        eb2 = None
        dphi_imp = None
        if x2 is not None:
            eb2 = estimate_basic(x2, fs=float(fs_in or fs), window=effw_imp)
            try:
                dphi_imp = estimate_phase_diff(x1, x2, fs=float(fs_in or fs), window=effw_imp, f_hint=eb1.get("f_est"))
            except Exception:
                dphi_imp = None

        # 绘图
        pg_left, pg_right = st.columns([1, 2])
        with pg_left:
            st.metric("CH1 A_rms (dBFS)（相对满量程）", f"{eb1['a_rms_dbfs']:.2f}")
            st.metric("CH1 f_est (Hz)（频率估计）", f"{eb1['f_est']:.3f}")
            if eb2 is not None:
                st.metric("CH2 A_rms (dBFS)（相对满量程）", f"{eb2['a_rms_dbfs']:.2f}")
                st.metric("CH2 f_est (Hz)（频率估计）", f"{eb2['f_est']:.3f}")
                if dphi_imp is not None:
                    st.metric("Δφ_est(deg)", f"{dphi_imp:.2f}")
        with pg_right:
            if disp == "CH2" and x2 is not None:
                fig = _plot_time(x2, fs=float(fs_in or fs)) if plot_mode == "time" else _plot_spectrum_with_b(x2, fs=float(fs_in or fs), window_name=effw_imp, use_dbfs=(amp_unit=="dBFS"))
            elif disp == "Overlay" and x2 is not None:
                if plot_mode == "time":
                    fig = go.Figure()
                    t = np.arange(len(x1)) / float(fs_in or fs)
                    fig.add_trace(go.Scatter(x=t, y=x1, mode="lines", name="CH1"))
                    fig.add_trace(go.Scatter(x=t, y=x2, mode="lines", name="CH2"))
                    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Time (s)", yaxis_title="Amplitude (FS=1)")
                else:
                    s1 = compute_spectrum(x1, fs=float(fs_in or fs), window=effw_imp)
                    s2 = compute_spectrum(x2, fs=float(fs_in or fs), window=effw_imp)
                    y1mag = s1["mag_dbfs"] if amp_unit == "dBFS" else s1["mag_lin"]
                    y2mag = s2["mag_dbfs"] if amp_unit == "dBFS" else s2["mag_lin"]
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=s1["freqs"], y=y1mag, mode="lines", name="CH1"))
                    fig.add_trace(go.Scatter(x=s2["freqs"], y=y2mag, mode="lines", name="CH2"))
                    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Frequency (Hz)", yaxis_title=("Amplitude (dBFS)" if amp_unit=="dBFS" else "Amplitude (approx)"))
            else:
                fig = _plot_time(x1, fs=float(fs_in or fs)) if plot_mode == "time" else _plot_spectrum_with_b(x1, fs=float(fs_in or fs), window_name=effw_imp, use_dbfs=(amp_unit=="dBFS"))
            st.plotly_chart(fig, use_container_width=True)

        # 验证面板（目标/容差/自整定）
        st.subheader("验证面板")
        # 目标值（默认取估计值，便于演示）
        f0_tgt = st.number_input("目标 f0 (Hz)", value=float(eb1["f_est"]))
        a_rms_dbfs_tgt = st.number_input("目标 A_rms(dBFS)", value=float(eb1["a_rms_dbfs"]))
        phase_tgt = st.number_input("目标 Δφ(deg)", value=float(dphi_imp if dphi_imp is not None else 0.0)) if x2 is not None else None

        # 容差（默认建议）
        f_bin_factor = st.number_input("频率容差·bin倍数", value=0.25, min_value=0.0, step=0.05)
        a_dbfs_abs = st.number_input("幅值容差(dB)", value=0.5, min_value=0.0, step=0.1)
        phase_deg_abs = st.number_input("相位容差(deg)", value=1.0, min_value=0.0, step=0.1)

        # 计算 PASS/FAIL
        from tools.simgen.validate import verify as _verify
        tol = {"f_bin_factor": f_bin_factor, "a_dbfs_abs": a_dbfs_abs, "phase_deg_abs": phase_deg_abs, "thd_db_abs": thd_db_abs, "snr_db_abs": snr_db_abs}
        targets = {"f0": f0_tgt, "a_rms_dbfs": a_rms_dbfs_tgt}
        if phase_tgt is not None:
            targets["phase_deg"] = phase_tgt
        rep = _verify(x1, fs=float(fs_in or fs), window=effw_imp, y=x2, tolerances=tol, targets=targets)
        st.json(rep)
        # 额外摘要：THD/SNR
        ests = rep.get("estimates", {})
        st.caption("验证摘要：")
        c1, c2 = st.columns(2)
        with c1:
            if "thd_db" in ests:
                st.metric("THD (dB)", f"{float(ests['thd_db']):.2f}")
        with c2:
            if "snr_db" in ests:
                st.metric("SNR (dB)", f"{float(ests['snr_db']):.2f}")

        # 自整定（幅值/频率简单闭环）：仅对导入数据做后处理（缩放/重采样）
        st.subheader("一键自整定（后处理）")
        do_amp = st.checkbox("调整幅值以匹配目标 A_rms(dBFS)", value=True)
        do_freq = st.checkbox("调整频率以匹配目标 f0（重采样）", value=False)
        if st.button("执行自整定并更新显示"):
            x1_adj = x1.copy()
            x2_adj = x2.copy() if x2 is not None else None
            fs_cur = float(fs_in or fs)
            # 幅值调节
            if do_amp:
                # 线性比例：根据 A_rms 比例修正
                a_rms_cur = float(eb1["a_rms"])  # 线性
                a_rms_tgt_lin = 10.0 ** (a_rms_dbfs_tgt / 20.0)
                if a_rms_cur > 1e-12:
                    scale = a_rms_tgt_lin / a_rms_cur
                    x1_adj *= scale
                    if x2_adj is not None:
                        x2_adj *= scale
                    st.info(f"幅值缩放比例 scale={scale:.6f}")
            # 频率调节（重采样）
            if do_freq:
                ferr = float(eb1["f_est"]) - float(f0_tgt)
                if abs(float(eb1["f_est"])) > 1e-9:
                    ratio = float(f0_tgt) / float(eb1["f_est"])
                    fs_new = fs_cur * ratio
                    st.info(f"重采样比率 ratio={ratio:.8f}，新Fs≈{fs_new:.3f} Hz")
                    x1_adj, fs_new = _resample_to(x1_adj[:, None], fs_cur, fs_new, n_dst=len(x1_adj))
                    x1_adj = x1_adj[:, 0]
                    if x2_adj is not None:
                        x2_adj, _ = _resample_to(x2_adj[:, None], fs_cur, fs_new, n_dst=len(x2_adj))
                        x2_adj = x2_adj[:, 0]
                    fs_cur = fs_new

            # 相位建议（仅提示，不直接修改数据）
            if (x2 is not None) and (phase_tgt is not None) and (dphi_imp is not None):
                st.info(f"相位建议：将 Δφ 调整 {float(phase_tgt) - float(dphi_imp):+.2f} 度 以匹配目标")

            # 更新显示（仅本地变量）
            x1[:] = x1_adj
            if x2 is not None and x2_adj is not None:
                x2[:] = x2_adj
            # 重新计算并展示
            st.experimental_rerun()

        # 导出（含 verification.json 与 config.yaml via PyYAML）
        st.subheader("导出（含验证与配置）")
        default_dir = Path(__file__).resolve().parents[1] / "generated"
        default_dir.mkdir(parents=True, exist_ok=True)
        prefix_imp = st.text_input("导出前缀", value="imported")
        signed_imp = st.checkbox("signed（两补编码）_import", value=True)
        sel_formats_imp = st.multiselect("格式_import", ["mem", "npy", "csv"], default=["mem", "npy", "csv"])
        if st.button("导出导入数据"):
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            base = f"{prefix_imp}_Fs{int(fs_in or fs)}_N{(len(x1))}_bits{int(bits)}_{ts}"
            q1 = map_to_adc(x1, bits=int(bits), signed=signed_imp)
            q2 = map_to_adc(x2, bits=int(bits), signed=signed_imp) if x2 is not None else None
            saved = []
            if "mem" in sel_formats_imp:
                p1 = default_dir / f"{base}_CH1.mem"
                save_mem(q1, p1, bits=int(bits), signed=signed_imp)
                saved.append(str(p1))
                if q2 is not None:
                    p2 = default_dir / f"{base}_CH2.mem"
                    save_mem(q2, p2, bits=int(bits), signed=signed_imp)
                    saved.append(str(p2))
            if "npy" in sel_formats_imp:
                p1 = default_dir / f"{base}_CH1.npy"
                save_npy(q1, p1)
                saved.append(str(p1))
                if q2 is not None:
                    p2 = default_dir / f"{base}_CH2.npy"
                    save_npy(q2, p2)
                    saved.append(str(p2))
            if "csv" in sel_formats_imp:
                p1 = default_dir / f"{base}_CH1.csv"
                save_csv(q1, p1)
                saved.append(str(p1))
                if q2 is not None:
                    p2 = default_dir / f"{base}_CH2.csv"
                    save_csv(q2, p2)
                    saved.append(str(p2))

            # metrics & verification（含 THD/SNR 与 Δf）
            import json
            from tools.simgen.validate import verify as _verify
            rep = _verify(x1, fs=float(fs_in or fs), window=effw_imp, y=x2, tolerances=tol, targets=targets)
            sp1 = compute_spectrum(x1, fs=float(fs_in or fs), window=effw_imp)
            bin_width = float(sp1["meta"]["bin_width"])
            thd1 = estimate_thd(x1, fs=float(fs_in or fs), window=effw_imp)
            sn1 = estimate_snr(x1, fs=float(fs_in or fs), window=effw_imp)
            thd2 = estimate_thd(x2, fs=float(fs_in or fs), window=effw_imp) if x2 is not None else None
            sn2 = estimate_snr(x2, fs=float(fs_in or fs), window=effw_imp) if x2 is not None else None
            metrics = {
                "fs": float(fs_in or fs),
                "n": int(len(x1)),
                "window": str(effw_imp),
                "bin_width": bin_width,
                "delta_phi_est_deg": dphi_imp,
                "ch1": {"basic": eb1, "thd": thd1, "snr": sn1},
                "ch2": ({"basic": eb2, "thd": thd2, "snr": sn2} if eb2 is not None else None),
            }
            mp = default_dir / f"{base}_metrics.json"
            with mp.open("w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2, ensure_ascii=False)
            saved.append(str(mp))
            vp = default_dir / f"{base}_verification.json"
            with vp.open("w", encoding="utf-8") as f:
                json.dump(rep, f, indent=2, ensure_ascii=False)

            # config.yaml via PyYAML（回退到手写）
            cfg = {
                "timestamp": ts,
                "fs": float(fs_in or fs),
                "n": len(x1),
                "bits": int(bits),
                "signed": bool(signed_imp),
                "window": str(effw_imp),
                "from_file": str(in_path),
                "mode": "import",
            }
            yp = default_dir / f"{base}_config.yaml"
            try:
                import yaml  # type: ignore

                with yp.open("w", encoding="utf-8") as f:
                    yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
            except Exception:
                with yp.open("w", encoding="utf-8") as f:
                    for k, v in cfg.items():
                        f.write(f"{k}: {v}\n")
            saved.append(str(yp))

            if saved:
                st.success("已导出:\n" + "\n".join(saved))
