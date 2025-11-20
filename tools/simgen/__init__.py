"""simgen 包（统一导出）

说明
- 为 UI 与脚本提供统一入口：
  * 生成：generate（来自 signals）
  * 量化：map_to_adc, quantize（来自 quantize）
  * 导出：若存在 export 模块，则回退式导出 save_mem/save_npy/save_csv
"""

from .signals import generate, awgn  # A：信号生成 + 噪声
from .quantize import map_to_adc, quantize  # A：量化入口

# C：导出能力（若模块尚未实现，则忽略 ImportError）
try:  # noqa: SIM105
    from .export import save_mem, save_npy, save_csv  # type: ignore
except Exception:  # 导出模块可能尚未就绪
    save_mem = None  # type: ignore
    save_npy = None  # type: ignore
    save_csv = None  # type: ignore

__all__ = [
    "generate",
    "awgn",
    "map_to_adc",
    "quantize",
]

if save_mem is not None:
    __all__ += ["save_mem", "save_npy", "save_csv"]
