# triton-kernel-opt

基于 OpenAI Triton 官方算子写法（Online Softmax 与 Grouped GEMM）整理的算子融合练习与编译产物剖析仓库。主要在本机 RTX 4080 SUPER 上对比访存受限算子与计算受限算子的融合效果，并通过导出 `ttir / ttgir / llir / ptx / cubin` 观察软件流水线（`num_stages`）、共享内存硬上限、物理寄存器溢出（`cuobjdump`）以及 L2 缓存分组重排与矩阵规模的关系。

说明：工程脚手架与初版代码在 AI 辅助下搭建，受控基线设计、交错测速、`cuobjdump` 资源核对与结论整理均在本机实测完成。

## 实验环境与目录结构

本机环境：
- GPU：NVIDIA GeForce RTX 4080 SUPER（Ada `sm_89`，80 SMs，16 GB GDDR6X 理论带宽 736.0 GB/s，片上 L2 Cache 64 MiB）
- 算力基线：公版 Boost 2550 MHz 下 FP16 Tensor Core（FP32 累加）标称峰值为 104.4 TFLOPS；本机非公版卡实测满载 Boost 频率约 2820 MHz（按 `80 SM * 4 TC * 128 FLOPs/clk` 换算动态峰值约 115.5 TFLOPS）
- 软件版本：Ubuntu 24.04，Driver 595.99.02，Python 3.12，PyTorch 2.11.0+cu128，Triton 3.6.0

目录结构：
- `src/triton_opt/softmax.py`：`N <= 8192` 单块寄存器融合 Softmax 与 `N > 8192` 两遍流式分块 Online Softmax
- `src/triton_opt/fused_gemm.py`：带 `GROUP_SIZE_M` L2 分组重排与可选 `Bias + ReLU` 寄存器尾声的 2D 分块 FP16 GEMM（含 `@triton.autotune` 与固定参数两个入口）
- `src/triton_opt/ir_inspector.py`：导出 `ttir / ttgir / llir / ptx / cubin`，统计 PTX `cp.async` 指令数并调用 `cuobjdump -res-usage` 读取 `.cubin` 栈帧大小
- `tests/`：29 项 `pytest` 精度测试（覆盖非 2 幂次、非对齐矩阵尺寸与 128K 长序列）
- `benchmarks/`：`bench_softmax.py`、`bench_gemm.py`、`ablation_ir.py` 及 MLIR Pass 日志导出脚本

## 运行方式

```bash
pip install -e .
pytest -v

python3 benchmarks/bench_softmax.py
python3 benchmarks/bench_gemm.py
python3 benchmarks/ablation_ir.py
```

## 实验结果与分析

### 1. 自适应分块 Softmax（访存受限）

所有配置均使用 `triton.testing.do_bench`（每次迭代间自动冲刷 L2 缓存）测量冷显存访问耗时。
- `EffBW`：统一按算法最小理论读写量 `2MN`（1 读 1 写）折算有效带宽，用来横向比较快慢；
- `Nominal 2/3MN BW`：单块路径按 `2MN`、两遍分块路径按名义 `3MN`（2 读 1 写）折算。

| Shape (FP16) | Path | Naive(us) | Torch(us) | Ours(us) | vs Torch | Torch EffBW | Ours EffBW (%736GB/s) | Nominal 2/3MN BW |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| 4096x1024 | Single(2MN) | 72.6 | 39.1 | 31.4 | 1.25x | 428.6 | 534.5 (72.6%) | 534.5 |
| 4096x2048 | Single(2MN) | 120.0 | 72.4 | 61.8 | 1.17x | 463.4 | 542.6 (73.7%) | 542.6 |
| 4096x4096 | Single(2MN) | 271.4 | 140.9 | 118.2 | 1.19x | 476.4 | 567.7 (77.1%) | 567.7 |
| 4096x8192 | Single(2MN) | 868.1 | 252.5 | 237.6 | 1.06x | 531.5 | 564.9 (76.8%) | 564.9 |
| 4096x16384 | Chunked(3MN) | 1838.9 | 476.6 | 476.6 | 1.00x | 563.2 | 563.2 (76.5%) | 844.8 |
| 4096x32768 | Chunked(3MN) | 3559.4 | 945.4 | 1126.6 | 0.84x | 567.9 | 476.5 (64.7%) | 714.8 |
| 4096x65536 | Chunked(3MN) | 7100.6 | 1853.1 | 2693.0 | 0.69x | 579.4 | 398.7 (54.2%) | 598.1 |

几点说明：
- 在 `N <= 8192` 的单块区间，每个 CTA 把一整行读进寄存器做完归约（PTX `shfl.sync.bfly.b32`）后直接写回，把未融合 5 步写法的约 `8MN` 显存访问压到 `2MN`，耗时优于 `torch.softmax`（`1.06x–1.25x`），最高有效带宽约 567.7 GB/s（理论峰值的 77.1%）。
- 超过 8192 后切入两遍流式 Online Softmax（Pass 1 用 `l_i = l_i * exp(m_i - m_new) + sum(...)` 同步维护最大值与分母，Pass 2 归一化写回），解决了超长序列单块寄存器/SRAM 装不下的容量问题；但由于目前 `grid = (M,)` 仍由单个 CTA 在循环里串行扫完一整行的所有 `BLOCK_N=2048` 分块，在 `N = 32768 / 65536` 时比 `torch.softmax` 慢 16%–31%。
- `4096x16384` 一行的名义 `3MN` 带宽算出来是 `844.8 GB/s`（高于 `736 GB/s` 显存上限），并不是突破了硬件带宽，而是该尺寸总大小 128 MB（单行 32 KB），同一 CTA 在 Pass 2 重读该行时部分命中了片上 64 MiB L2 Cache，实际发生的 GDDR6X 流量小于 `3MN`；扩到 `4096x65536`（总张量 512 MB 冲刷 L2）后回落到 598.1 GB/s。

### 2. 2D 分块 FP16 GEMM 与尾声融合受控对照（计算受限）

小尺寸（`512 / 1024`，单次耗时 6–34 us）采用 `do_bench_cudagraph` 剥离 Python 启动开销；为了把“尾声融合本身的收益”和“Triton GEMM 与 cuBLAS 的主核速度差异”拆开，表中单独增加了 `Triton+Unfused Epi`（同一个 Triton GEMM 核输出后接 PyTorch 的 `+ bias` 和 `relu`）做受控对比：

`[GPU Clock] Observed active SM Boost Clock: 2820 MHz (nominal 2550 MHz = 104.4 TF; @ 2820 MHz hardware peak = 115.5 TF)`

| M=N=K | cuBLAS GEMM | Triton GEMM | cuBLAS+Bias+ReLU | Triton+Unfused Epi | Triton Fused Epi | Pure Epi Gain | vs PyTorch |
| :--- | :--- | :--- | ---: | ---: | :--- | ---: | ---: |
| 512x512x512 (CG) | 5.6 us (48.0 TF) | 8.1 us (33.0 TF) | 8.5 us | 11.0 us | 8.3 ± 0.0 us (32.4 TF) | 1.33x | 1.02x |
| 1024x1024x1024 (CG) | 28.1 us (76.5 TF) | 28.2 us (76.2 TF) | 33.7 us | 33.8 us | 29.3 ± 0.1 us (73.4 TF) | 1.15x | 1.15x |
| 2048x2048x2048 | 213.2 us (80.6 TF) | 186.5 us (92.1 TF) | 231.3 us | 205.9 us | 186.7 ± 4.3 us (92.0 TF) | 1.10x | 1.24x |
| 4096x4096x4096 | 1437.0 us (95.6 TF) | 1345.8 us (102.1 TF) | 1550.0 us | 1471.7 us | 1342.0 ± 19.5 us (102.4 TF) | 1.10x | 1.15x |

几点说明：
- 单独看纯尾声融合（`Triton+Unfused Epi` vs `Triton Fused Epi`）：在 FP32 累加器写回显存前原地完成 `Bias + ReLU`，省去了两次额外逐元素 Kernel 与中间结果读写。在 `512` 上从 `11.0 us` 降到 `8.3 us`（`1.33x`），`1024` 上从 `33.8 us` 降到 `29.3 us`（`1.15x`），`4096` 上省掉约 `130 us`（`1.10x`）。随着矩阵增大，主循环计算按 $O(N^3)$ 增长而尾声访存按 $O(N^2)$ 增长，融合占比自然下降。
- 在 `2048` 和 `4096` 上，相对 `PyTorch (cuBLAS+Bias+ReLU)` 的总加速比（`1.24x` / `1.15x`）里同时包含了“该形状下 autotune 选出的 Triton GEMM 主核比默认 cuBLAS 略快”和“尾声融合”两部分因素。`4096` 实测 `102.4 TF` 约为当前 2820 MHz 动态运行频率下理论峰值（115.5 TF）的 88.7%。

### 3. 编译器流水线、寄存器溢出与 L2 Swizzling 消融

#### 实验 A：软件流水线级数（`num_stages`，固定 `4096^3, 128x128x32, num_warps=8`）

| num_stages | Shared Mem | PTX cp.async | n_regs | Stack Frame(B) | Latency | TFLOPS |
| ---: | :--- | ---: | ---: | ---: | :--- | ---: |
| 1 | 32.0 KB | 0 | 128 | 0 | 1.714 ms | 80.2 |
| 2 | 32.0 KB | 14 | 128 | 0 | 1.509 ms | 91.1 |
| 3 | 32.0 KB | 20 | 156 | 0 | 1.461 ms | 94.0 |
| 4 | 48.0 KB | 26 | 156 | 0 | 1.455 ms | 94.4 |
| 5 | 64.0 KB | 32 | 156 | 0 | 1.459 ms | 94.2 |

`num_stages=1` 时 PTX 中没有 `cp.async` 指令，访存与计算同步串行；升到 `3` 级流水后编译器生成 20 条 `cp.async` 异步预取指令将下一轮分块直接搬入 Shared Memory 多缓冲队列，吞吐提升约 17.2%（`80.2 -> 94.0 TF`）。`stages >= 3` 后由于单 CTA 已占用 `256 * 156 = 39,936` 个寄存器（单 SM 总量为 65,536，只能驻留 1 个 CTA），共享内存从 32 KB 涨到 64 KB 不会进一步减少驻留 CTA 数，吞吐基本持平。

#### 实验 B：寄存器占用、片外栈帧溢出与 99 KB 共享内存上限

| Case | Config | Shared Mem | n_regs | n_spills(words) | cubin STACK | TFLOPS / Status |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| Baseline (1 CTA/SM, 8 warps) | 128x128x32 (w=8, s=3) | 32.0 KB | 156 | 0 | 0 B | 94.8 |
| Fewer Warps (2 CTA/SM, 8 warps) | 128x128x32 (w=4, s=3) | 32.0 KB | 252 | 0 | 0 B | 99.0 |
| Heavy Spill (Huge Tile) | 256x256x64 (w=4, s=2) | 64.0 KB | 40 | 2722 | 10888 B | 2.3 |
| Exceed 99KB SRAM Limit | 256x256x64 (w=4, s=3) | > 99 KB | N/A | N/A | N/A | `ERR: OutOfResources` |

用 `cuobjdump -res-usage` 核对第 3 行生成的 `ir_artifacts/gemm_spill_256.cubin` 输出如下：
```text
Function _fused_gemm_body:
 REG:40 STACK:10888 SHARED:0 LOCAL:0 CONSTANT[0]:424 TEXTURE:0 SURFACE:0 SAMPLER:0
```

几点说明：
- `w=8` 与 `w=4` 的占用率与寄存器复用对比：`w=8`（256 线程）每 CTA 需 `156 * 256 = 39,936` 个寄存器，单 SM 放 1 个 CTA（共 8 个驻留 Warp）；切成 `w=4`（128 线程）后每线程用 `252` 个寄存器（未超 255 上限，0 溢出），按硬件粒度对齐后每 CTA 占 `32,768` 个寄存器和 `32 KB` 共享内存，单 SM 刚好能同时放下 2 个 CTA（`32768 * 2 = 65536` 寄存器、`64 KB <= 100 KB` 共享内存，驻留总 Warp 数同样是 8 个），但每个 Warp 负责的输出子块大了一倍，寄存器内数据复用更高，吞吐升至 99.0 TF。
- `Heavy Spill` 行的 `REG:40 STACK:10888`：把分块扩到 `256x256x64 (w=4)` 时，`256*256` 个 FP32 累加器平摊给 128 个线程，单线程仅累加器就要 512 个寄存器，远超单线程 255 个物理寄存器的硬件上限。`ptxas` 无法在寄存器内完成分配，将大批数据回退至片外 Local Memory 的 `10,888 B` 栈帧（对应 Triton `n_spills = 2722` 个 4 字节 word，`ptxas -v` 显示约 2.4 万字节 spill load/store），只留 40 个活跃工作寄存器；同时 64 KB 共享内存又把驻留卡在 1 CTA/SM 无法靠切块掩盖显存延迟，吞吐跌至 2.3 TF。再把 `num_stages` 加到 3 则超出 RTX 4080S 单块 99 KiB 动态共享内存上限，编译期直接报 `OutOfResources`。

#### 实验 C：L2 Cache Swizzling 与 64 MiB L2 容量关系（交错测量取中位数）

| Matrix Size | No Swizzle (TF) | Swizzle=8 (TF) | Gain |
| :--- | ---: | ---: | ---: |
| 4096x4096 (A+B=64MB) | 94.2 | 94.4 | +0.2% |
| 8192x8192 (A+B=256MB) | 91.8 | 95.4 | +3.9% |
| 12288x12288 (A+B=576MB) | 78.7 | 96.7 | +22.9% |

交错测量消除了先后运行的温度/频率漂移后，规律与 RTX 4080S 的 64 MiB L2 容量完全吻合：`4096x4096` 下 A、B 两张 FP16 矩阵合计正好 64 MB，基本能直接留在 L2 内，因此行优先和分组重排几乎没有差别（`+0.2%`）；当矩阵增大到 `8192`（256 MB）和 `12288`（576 MB，远超 64 MB L2）时，朴素行优先一次横扫整行所有列块会把 L2 反复冲刷，吞吐掉到 78.7 TF，而 `GROUP_SIZE_M=8` 让并发 SM 聚成二维小块共享 A 行与 B 列，保持在 96.7 TF（`+22.9%`）。

## 本仓库 GEMM 内核的 `ttir -> ttgir` 降级片段对照

从 `ablation_ir.py` 导出的 `ir_artifacts/gemm_w4_s3.{ttir,ttgir}` 中截取主循环 `tt.dot` 前后的真实变化：

1. `ttir` 层（硬件无关块级张量，无 Warp / Shared Memory 概念；跨架构路线如 `triton-shared` 即在此层对接 `MLIR Linalg`）：
```mlir
%b_68   = tt.load %b_ptrs_52, %b_67, %cst : tensor<32x128x!tt.ptr<f16>>
%acc_69 = tt.dot %a_61, %b_68, %acc_53, inputPrecision = tf32 :
            tensor<128x32xf16> * tensor<32x128xf16> -> tensor<128x128xf32>
```

2. `ttgir` 层（经过 `ConvertTritonToTritonGPU`、`TritonGPUAccelerateMatmul`、`TritonGPUPipeline` 后注入硬件布局）：
```mlir
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma      = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
#shared1  = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
...
%b_125   = ttg.memdesc_index %b_47[%stage] : !ttg.memdesc<2x32x128xf16, #shared1, #smem, mutable> -> ...
%b_126   = ttg.local_load %b_125 : ... -> tensor<32x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
%acc_127 = tt.dot %a_124, %b_126, %arg11 : ... -> tensor<128x128xf32, #mma>
```
可以看到全局指针被加上 `#blocked` 合并访存布局，循环预取缓冲变成带 XOR Swizzle 的 `#shared` 多级共享内存描述符，累加器 `acc` 则直接以 `#mma`（对应 Ada Tensor Core `m16n8k16` 指令）布局驻留在线程寄存器中完成乘加与后续的 `Bias + ReLU` 尾声。

## 目前已知的局限

1. 未改动编译器源码：本仓库工作在 Triton Python 内核层与编译产物（IR / PTX / cubin）分析层，尚未修改 Triton 编译器的 C++ / MLIR Pass，也还未将导出的 `ttir` 通过 `triton-shared` 接入另一个 `mlir-linalg-opt` 仓库跑通闭环。
2. 超长序列 Softmax 并行度：当 `N > 8192` 时目前仍采用“单行绑定单个 CTA 串行扫完所有分块”且固定 `BLOCK_N=2048, num_warps=8`，在 `N >= 32768` 时吞吐落后于 `torch.softmax`；进一步优化需将单行拆给多个 CTA 并行归约。
3. 硬件计数器与锁频：目前未安装 Nsight Compute（`ncu`）直接采集 `dram__bytes` 和 L2 命中率硬件指标，也未通过 `sudo nvidia-smi -lgc` 锁死 GPU 频率（目前采用交错重复取中位数及实时记录 SM Boost 频率来降低波动影响）。
