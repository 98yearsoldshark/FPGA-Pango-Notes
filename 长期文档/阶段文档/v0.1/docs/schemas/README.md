# Schema for metrics.json and verification.json (v0.1)

本目录提供 v0.1 固定字段约定与 JSON Schema：
- metrics.schema.json：指标导出（生成/导入两模式通用）
- verification.schema.json：验证闭环报告

约定（单位）
- 频率：Hz
- 幅值（线性）：相对 FS（FS-peak=1.0）
- dBFS：以 FS-peak 为 0 dBFS
- 相位：deg
- Δf（bin_width）：fs/nfft

示例 metrics.json（简版）
```
{
  "fs": 96000.0,
  "n": 8192,
  "window": "hann",
  "bin_width": 11.71875,
  "delta_phi_est_deg": 30.0,
  "ch1": {
    "f_est": 1000.18,
    "a_rms": 0.3536,
    "a_rms_dbfs": -9.03,
    "duty": null,
    "meta": { "bin_width": 11.71875 },
    "thd": { "thd_db": -124.0 },
    "snr": { "snr_db": 72.5, "sndr_db": 71.8, "bin_width": 11.71875 }
  },
  "ch2": null
}
```

示例 verification.json（简版）
```
{
  "estimates": {
    "f_est": 1000.18,
    "a_rms_dbfs": -9.03,
    "duty_pct": null,
    "phase_deg": 30.02,
    "thd_db": -124.0,
    "snr_db": 72.5,
    "sndr_db": 71.8,
    "bin_width": 11.71875
  },
  "targets": { "f0": 1000.0, "a_rms_dbfs": -9.03, "phase_deg": 30.0 },
  "tolerances": { "f_bin_factor": 0.25, "a_dbfs_abs": 0.5, "phase_deg_abs": 1.0 },
  "details": {
    "frequency": { "estimate": 1000.18, "target": 1000.0, "error": 0.18, "tolerance": 2.93, "pass": true },
    "amplitude": { "estimate": -9.03, "target": -9.03, "error": 0.0, "tolerance": 0.5, "pass": true },
    "phase": { "estimate": 30.02, "target": 30.0, "error": 0.02, "tolerance": 1.0, "pass": true }
  },
  "pass": true,
  "suggestions": [],
  "meta": { "fs": 96000.0, "nfft": 8192, "bin_width": 11.71875, "window": "hann", "coherent_gain": 0.5, "kaiser_beta": null }
}
```

使用方式
- 生成/导入导出时，建议按本 schema 补足可选字段（如 bin_width、THD/SNR、kaiser_beta），便于一致性校验与归档。
- JSON Schema 可用于验证工具（ajv/pykwalify 等）做格式检查。
