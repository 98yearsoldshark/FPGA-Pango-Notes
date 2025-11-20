# 02 FPGA 数据通路与 FFT

## 数据通路
- ADC → 同步/校准 → 双通道缓冲（BRAM/FIFO）→ 窗函数 → RFFT → 标定/指标
- 双通道同步：共时钟/触发；提供滑动窗口或块模式（N=2^k，≥1024）

## 窗口与补偿（与 v0.1 对齐）
- 窗口：rect/hann/hamming/blackman/kaiser(beta)
- coherent gain = mean(window)；单边谱峰值标定；DC/Nyquist 不加倍

## FFT 与频谱
- RFFT(N) → |X|；按 per-bin scale 还原峰值幅度
- bin_width = Fs/N；频率估计：主峰±1bin 抛物线插值

## 资源与时序
- FFT IP（厂商）+ 乘加/累加单元；流水线化；BRAM 双缓冲
- 刷新率：≥ 20 fps（指标计算与显示分离）

## 输出接口
- 频谱（可选下采样送显示）+ 指标给寄存器；可选导出到 DDR/外设

