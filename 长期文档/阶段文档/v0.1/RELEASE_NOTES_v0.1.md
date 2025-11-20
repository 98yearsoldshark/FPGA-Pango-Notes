# 仿真信号交互生成工具 v0.1 发布说明

主要特性
- 信号生成：单/双通道，AWGN，可选 realism（抖动/软限幅/谐波/杂散/DC）。
- 指标/验证：频率/幅值/占空比/THD/SNR/相位差；验证闭环与一键自整定（整 bin 选项）。
- 频谱与窗口：统一字典接口；rect/hann/hamming/blackman/kaiser(beta)。
- UI：生成/导入双模式；Kaiser β 输入；交织 .mem 导出；预设加载；验证/自整定与完整导出。
- 导出：.mem/.npy/.csv、交织 .mem、*_metrics.json、*_verification.json、*_config.yaml。

目录概览
- tools/ 代码与UI、预设、脚本（_smoke_* 与 _release_check）。
- docs/ 赛道要求与设计文档（含文档拆分）。

快速开始
1) 安装依赖：`pip install -r tools/requirements.txt`
2) 运行校验：`python tools/simgen/_release_check.py`（预期 PASS）
3) 启动UI：`streamlit run tools/simgen/ui_app.py`

注意
- 若缺少 soundfile/scipy/pyyaml，将自动回退到兼容路径，不影响核心流程。
