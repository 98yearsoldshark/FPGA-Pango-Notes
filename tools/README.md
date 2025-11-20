# simgen 工具使用说明（v0.1）

简介
- 交互式信号生成与分析工具，面向 FPGA 仿真/联调：单/双通道、AWGN、realism（抖动/软限幅/谐波/杂散/DC），统一频谱/指标/验证与导出。
- dBFS 基准：FS-peak=1.0；满幅正弦 A_rms ≈ -3.01 dBFS。

环境与安装
- Python 3.9+（建议虚拟环境）
- 安装依赖：
  ```bash
  pip install -r tools/requirements.txt
  ```

快速启动
- 运行发布校验（可选）：
  ```bash
  python tools/simgen/_release_check.py
  ```
- 启动 UI：
  ```bash
  streamlit run tools/simgen/ui_app.py
  ```

功能概览
- 生成模式（UI 左侧参数 → 右侧图表/导出）：
  - 参数：`Fs / N / bits / wave / f0 / amp / duty / window / seed`。
  - 窗口：rect, hann, hamming, blackman, kaiser（支持 `kaiser:beta` 或 `kaiser(14)`）。
  - 双通道：`enable_CH2 / Δφ(deg) / Δamp(dB)`；显示 CH1/CH2/Overlay 与 Δφ 估计。
  - 频谱显示：线性或 dBFS 切换（统一 coherent gain 补偿与单边峰值标定）。
  - 验证与自整定：一键生成 verification.json（闭环判定），可给出整定建议（整 bin/幅值/相位等）。
  - 导出：`.mem/.npy/.csv`（CH1/CH2 独立与交织 `.mem`）、`*_metrics.json`、`*_config.yaml`。

- 导入模式（WAV/CSV → 预处理 → 指标/验证/导出）：
  - 支持 `.wav`（1/2 通道 PCM/float）与 `.csv`（[t, ch1[, ch2]] 或仅 [ch1[, ch2]]，需提供 Fs）。
  - 可选重采样至侧栏 `Fs/N`、幅度归一化与区段截取。
  - 指标：CH1/CH2 基本指标与 Δφ；验证面板可设容差并导出 `*_verification.json`；提供幅值/频率自整定（后处理）。

预设与示例
- 预设：`tools/examples/presets/*.yaml`（满幅单音、THD=-40 dB、spur@3kHz、jitter 100 ps/5 ns、soft-clip 等）。
- UI 顶部“加载预设”可一键填充参数；命名含 window/kaiser β/seed 等。
- 脚本：
  - `python tools/simgen/_smoke_a.py`（信号/量化冒烟）
  - `python tools/simgen/_smoke_b.py`（FFT/指标/验证冒烟，输出 verification*.json）
  - `python tools/simgen/_smoke_realism.py`（预设对比，展示谐波/杂散/底噪变化）

导出与命名
- `.mem`：逐行十六进制，两补编码，按位宽零填充（适配 `$readmemh`）。
- 交织 `.mem`：`CH1[0], CH2[0], CH1[1], CH2[1], ...`，命名 `<base>_interleaved.mem`。
- 单/双通道文件：`_CH1.* / _CH2.*`；其余：`*_metrics.json`（含 basic/THD/SNR 与 window/bin_width 等）、`*_verification.json`（闭环报告）、`*_config.yaml`（完整生成/导入参数）。
- 命名规则：`<prefix>_Fs<N>_N<M>_bits<B>_YYYYmmdd_HHMMSS[_CH1|_CH2|_interleaved].ext`；输出目录 `tools/generated/` 自动创建。

高级能力（v0.1）
- realism（可选）：采样抖动（RMS ps，正弦相位重合成）、软限幅（tanh）、谐波/杂散注入、DC 偏置/漂移。
- 验证闭环与自整定：
  - 容差默认：频率 ≤ 0.25·Δf；幅值 ≤ 0.5 dB；THD ≤ 0.5 dB；SNR ≤ 1 dB；相位差 ≤ 1°。
  - 自整定支持整 bin、幅值按 RMS 比例、相位差直接增量（CH2）。

注意事项
- dBFS 基准统一为 FS-peak=1.0；请与 FPGA 端窗口/补偿规则保持一致（避免 1–2 dB 系统偏差）。
- 缺少可选依赖（`soundfile/scipy/pyyaml`）时将自动回退到兼容路径（WAV 读取/重采样/YAML 写入）。
- 交互绘图建议 N≤32k；更大 N 可使用冒烟脚本或降低显示分辨率。

常见问题
- Kaiser β 输入：UI 中选择 `kaiser` 后填写 β，例如 `14`，会自动组合为 `kaiser:14` 传入。
- 交织 `.mem` 与 FPGA：若需一次读入两通道，请在仿真侧按交织顺序解包或用 ROM 交替地址读取。

目录速览
- `tools/simgen/`：核心模块（signals/quantize/fft/metrics/export/realism/validate/io/ui_app）。
- `tools/examples/presets/`：常用预设。
- `tools/generated/`：导出目录（自动创建，含 `.gitignore`）。
