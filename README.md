# triton-kernel-opt

基于 OpenAI Triton 的典型算子融合实验与多级中间表示（IR）编译剖析仓库。

本项目在 Triton 官方算子范式基础上，针对访存受限（Memory-bound）与计算受限（Compute-bound）两类典型场景，实现了支持超长序列自适应分块的 **Online Softmax** 与集成 **L2 Cache Swizzling + Epilogue（Bias+ReLU）寄存器级融合** 的 **2D Tiled FP16 GEMM**；并从编译器视角对 `ttir → ttgir → llir → ptx` 降级流水线、异步拷贝软件流水线（`num_stages`）、共享内存硬上限及物理寄存器溢出（Register Spilling）进行了定量消融分析。

---

## 1. 实验软硬件环境

| 项目 | 参数规格 |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 4080 SUPER（Ada `sm_89`，80 SMs，16GB GDDR6X，64MB L2 Cache） |
| **硬件理论基线** | 显存带宽峰值：`736.0 GB/s` ｜ FP16 Tensor Core（FP32 累加，公版 Boost 2550MHz）：`104.4 TFLOPS` |
| **软件栈** | Ubuntu 24.04 · Driver `595.99.02` · Python `3.12` · `PyTorch 2.11.0+cu128` · `Triton 3.6.0` |

---

## 2. 目录结构与快速复现

```text
triton-kernel-opt/
├── pyproject.toml
├── src/triton_opt/
│   ├── ir_inspector.py        # 提取 CompiledKernel 硬件资源指标 (n_regs/n_spills/shared) 并导出 4 层 IR
│   ├── softmax.py             # 单块融合 Softmax (N<=8192) 与两遍流式分块 Online Softmax (N>8192)
│   └── fused_gemm.py          # 2D Tiled FP16 GEMM (L2 Swizzling + Bias/ReLU Epilogue + Autotune/Fixed 双入口)
├── tests/                     # pytest 数值精度回归测试（覆盖非 2 幂次、非对齐尺寸与 128K 超长序列）
└── benchmarks/                # 带宽、算力、编译器资源消融实验及 MLIR Pass 流抓取脚本
```

```bash
pip install -e .
pytest -v

# 复现全部基准测试与编译器消融实验
python3 benchmarks/bench_softmax.py
python3 benchmarks/bench_gemm.py
python3 benchmarks/ablation_ir.py
```

---

## 3. 核心实验数据与编译现象分析

### 3.1 访存受限算子：自适应分块 Online Softmax 带宽评估

对比未融合 5 步拆解实现（`Naive`，约 `8MN` 显存访问）、`torch.softmax` 与本仓库自适应实现：
* **`Effective BW`**：统一按算法最小理论访存量 `2MN` 折算，横向衡量端到端执行快慢；
* **`Hardware BW`**：按内核实际执行的全局访存指令量计算（`N <= 8192` 单块路径为 `2MN`；`N > 8192` 两遍流式分块递推路径为 `3MN`）。

| Shape (FP16) | Path | Naive(us) | Torch(us) | Ours(us) | Speedup vs Naive | Torch EffBW | Ours EffBW | Ours HW_BW (%Peak) |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| 4096x1024 | Single(2MN) | 73.6 | 42.6 | 32.8 | 2.24x | 394.3 | 511.4 | 511.4 (69.5%) |
| 4096x2048 | Single(2MN) | 118.9 | 68.0 | 59.8 | 1.99x | 493.7 | 561.1 | 561.1 (76.2%) |
| 4096x4096 | Single(2MN) | 267.3 | 133.2 | 112.7 | 2.37x | 503.9 | 595.3 | 595.3 (80.9%) |
| 4096x8192 | Single(2MN) | 828.2 | 233.7 | 229.1 | 3.62x | 574.3 | 586.0 | 586.0 (79.6%) |
| 4096x16384 | Chunked(3MN) | 1728.6 | 445.4 | 467.6 | 3.70x | 602.7 | 574.1 | 861.1 (117.0%) |
| 4096x32768 | Chunked(3MN) | 3411.7 | 899.1 | 1090.4 | 3.13x | 597.1 | 492.4 | 738.5 (100.3%) |
| 4096x65536 | Chunked(3MN) | 6877.1 | 1787.1 | 2604.6 | 2.64x | 600.8 | 412.2 | 618.4 (84.0%) |

**关键观察**：
1. **单块区间（`N <= 8192`）**：整行驻留寄存器，利用 PTX `shfl.sync.bfly.b32` 完成 Warp 内蝶形归约，端到端延迟优于 `torch.softmax`，相对未融合实现提速最高 **3.62x**（`4096x8192` 单张量达 `64MB`，未融合中间张量击穿 L2 Cache 导致耗时陡增，而融合核保持严格线性扩展）。
2. **L2 Cache 命中与冲刷现象（`N = 16384 → 65536`）**：在 `4096x16384`（单行 `32KB`）切入两遍扫描路径时，同一 CTA 在 Pass 2 重读该行数据时高概率命中片上 **64MB L2 Cache**，使名义 `3MN` 带宽达到 `861.1 GB/s (117.0%)`；当扩展至 `4096x65536`（总张量 `512MB`）时，L2 Cache 被并发块冲刷，Pass 2 退回真实 GDDR6X 访问，硬件带宽稳定在 **`618.4 GB/s`（物理峰值的 `84.0%`）**，同时彻底规避了超长序列单块 SRAM 容量溢出问题。

---

### 3.2 计算受限算子：2D Tiled FP16 GEMM 与 Epilogue 寄存器级融合

对比 `cuBLAS`（`torch.matmul`）及分离执行的 `torch.relu(torch.matmul(a, b) + bias)`：

| M=N=K | cuBLAS (TF) | Triton GEMM (%cuBLAS) | PyTorch MatMul+Bias+ReLU | Triton Epilogue Fused | Fused Speedup |
| :--- | ---: | :--- | :--- | :--- | :--- |
| 512x512x512 | 31.1 | 22.9 (73.7%) | 15.9 us (16.9 TF) | 12.2 us (21.9 TF) | **1.30x** |
| 1024x1024x1024 | 52.4 | 60.3 (115.0%) | 48.6 us (44.2 TF) | 31.2 us (68.8 TF) | **1.56x** |
| 2048x2048x2048 | 83.6 | 95.3 (114.0%) | 226.8 us (75.7 TF) | 185.4 us (92.7 TF) | **1.22x** |
| 4096x4096x4096 | 98.8 | 104.8 (106.1%) | 1501.0 us (91.6 TF) | 1310.5 us (104.9 TF) | **1.15x** |

**关键观察**：
1. **Epilogue 融合收益规律**：在 `512` 小尺寸下，虽然纯 GEMM 弱于手工特化的 `cuBLAS`，但通过在 FP32 累加器写回 HBM 前直接融合 `Bias + ReLU`，消除了额外两次 Kernel Launch 与中间显存往返，实现 **1.30x** 反超；在 `1024` 甜点区达 **1.56x**；随矩阵增至 `4096`，因主循环计算量按 $O(N^3)$ 增长而访存节省按 $O(N^2)$ 增长，融合加速比自然收敛至 **1.15x**（绝对耗时仍节省约 `190.5 us`）。
2. *注：`4096` 下实测达 `104.8 TFLOPS`，源于非公版显卡实际运行 GPU Boost 频率高于公版标称基线（2550 MHz），且 `@triton.autotune` 针对特定形状实测选出了最优流水配置（`128x128x32, warps=4, stages=4`）。*

---

### 3.3 编译器底层参数消融实验（$M=N=K=4096$, FP16）

#### 实验 A：软件流水线级数（`num_stages`）与 `cp.async` 延迟隐藏（固定 `128x128x32, warps=8`）

| num_stages | Shared Mem | n_regs | n_spills(B) | Latency | TFLOPS |
| ---: | :--- | ---: | ---: | :--- | ---: |
| 1 | 32.0 KB | 128 | 0 | 1.727 ms | 79.6 |
| 2 | 32.0 KB | 128 | 0 | 1.532 ms | 89.7 |
| 3 | 32.0 KB | 156 | 0 | 1.447 ms | 95.0 |
| 4 | 48.0 KB | 156 | 0 | 1.445 ms | 95.1 |
| 5 | 64.0 KB | 156 | 0 | 1.442 ms | 95.3 |

* 检查生成 PTX 可验证：`num_stages=1` 时 `cp.async` 指令数为 **0**（纯同步访存等待）；`num_stages=3` 时生成 **20 条 `cp.async`** 异步拷贝指令，计算与访存重叠使吞吐提升 **+19.3%**（`79.6 → 95.0 TF`）。
* `stages >= 3` 后访存延迟已被完全掩盖；同时由于 `256 线程 × 156 寄存器 = 39,936 寄存器/CTA`（单 SM 寄存器总量为 `65,536`），单 SM 驻留块数本就受限于 `1 CTA/SM`，因此共享内存从 `32KB` 增至 `64KB` 未进一步降低 Occupancy，吞吐保持平台期。

#### 实验 B：物理寄存器溢出（Register Spilling）与共享内存上限红线

| Case | Config | Shared Mem | n_regs | n_spills(B) | TFLOPS / Status |
| :--- | :--- | :--- | ---: | ---: | :--- |
| Baseline (Zero Spill) | 128x128x32 (w=8, s=3) | 32.0 KB | 156 | 0 | 94.8 |
| Near Reg Limit (Zero Spill) | 128x128x32 (w=4, s=3) | 32.0 KB | 252 | 0 | **101.2** |
| Heavy Spill (Huge Tile) | 256x256x64 (w=4, s=2) | 64.0 KB | 40 | **2722** | **2.3** |
| Exceed 99KB SRAM Limit | 256x256x64 (w=4, s=3) | > 99 KB | N/A | N/A | `ERR: OutOfResources` |

* **紧贴寄存器上限的最优点**：`w=4`（128 线程）使单线程寄存器升至 `252`（紧贴单线程 `255` 硬件上限但保持 `0` 溢出），减少跨 Warp 同步开销后吞吐升至 **101.2 TF**。
* **寄存器溢出崩盘**：将分块扩至 `256x256x64 (w=4)` 后，单线程仅累加器即需 512 个 FP32 寄存器，触发 **`2722 Bytes` 严重溢出**（后端 `ptxas` 将数据块回退至慢速 Local Memory 栈帧，仅保留 40 个活跃工作寄存器），吞吐断崖暴跌 **97.7%** 至 **2.3 TF**。*(注：PTX 采用无限虚拟寄存器，物理寄存器分配与溢出指令产生于 `ptxas` 生成 `cubin` SASS 阶段。)*
* **共享内存硬上限**：在 `256x256x64`（单级分块 `64KB`）下将 `num_stages` 增至 `3`，超出 RTX 4080S 单块动态共享内存上限（`~99KB`），触发编译期 `OutOfResources`。

#### 实验 C：L2 Cache Swizzling（`GROUP_SIZE_M=8` vs 朴素行优先）

| Matrix Size | No Swizzle (TF) | Swizzle=8 (TF) | Gain |
| :--- | ---: | ---: | :--- |
| 4096x4096 | 87.9 | 92.8 | **+5.5%** |
| 8192x8192 | 92.7 | 95.9 | **+3.4%** |

---

## 4. Triton 3.6 编译管线（MLIR Passes）关键阶段梳理

通过 `MLIR_ENABLE_DUMP=1` 追踪单配置 GEMM 编译全流程，核心降级分为四阶段：
1. **硬件无关 `ttir` 规范化**：`Inliner` → `TritonCombineOps` → `CSE` / `SymbolDCE`（纯块级张量语义；跨架构编译器如 `triton-shared` / `FlagTree` 即在此层对接 `MLIR Linalg`）。
2. **GPU 布局注入与矩阵核映射（`ttgir`）**：`ConvertTritonToTritonGPU`（引入 `#blocked` 布局）→ `TritonGPUCoalesce`（合并访存）→ `TritonGPUAccelerateMatmul`（将 `tt.dot` 映射至 Ada `#mma` Tensor Core 布局）→ `TritonGPURemoveLayoutConversions`（消除冗余布局转换）。
3. **软件流水线与片上存储分配**：`TritonGPUPipeline` & `TritonGPUCoalesceAsyncCopy`（改写 `scf.for` 生成多级异步预取结构）→ `AllocateSharedMemoryNv` → `SCFToControlFlowPass`。
4. **LLVM IR 与目标码生成**：`ConvertTritonGPUToLLVM` → `ConvertNVVMToLLVMPass` → `ReconcileUnrealizedCastsPass` → LLVM NVPTX 后端输出 `.ptx`，最终由 `ptxas` 分配物理寄存器产出 `cubin`。
