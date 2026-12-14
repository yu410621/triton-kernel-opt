# triton-kernel-opt

在 RTX 4080 SUPER 上用 Triton 写的两个融合算子：Softmax（访存受限）和 FP16 GEMM + Bias + ReLU 尾声（计算受限）。每个 kernel 都逐级导出 `ttir → ttgir → llir → ptx → cubin`，再用 IR、PTX 指令统计和 `cuobjdump` 核对流水线、寄存器、共享内存和 L2 复用对性能的实际影响。

> 工程脚手架与初版代码借助 AI 生成；受控基线设计、交错测速、`cuobjdump` 资源核对和结论整理在本机完成。

## 概览

| 项 | 内容 |
| :--- | :--- |
| 算子 | 融合 Softmax（单块寄存器版 + 两遍 Online 版）；FP16 GEMM + Bias + ReLU 尾声 |
| 优化手段 | 寄存器内归约、尾声融合、`GROUP_SIZE_M` L2 分组、`num_stages` 软件流水、autotune |
| 分析手段 | 五级产物导出、PTX 指令统计、`cuobjdump -res-usage`、寄存器 / 共享内存 / 占用率推算 |
| 测试 | 29 个 pytest：非 2 的幂、非对齐尺寸、128K 长序列 |
| 结果 | Softmax：N ≤ 8192 比 `torch.softmax` 快 1.07–1.19×，32K / 64K 长序列限制驻留后快 1.02–1.04×；GEMM 4096³ 达到 **102.4 TFLOPS**（当前频率下峰值的 88.7%）；尾声融合 1.10–1.33× |

**技术栈**

| 类别 | 使用 |
| :--- | :--- |
| 语言 | Python 3.12、Triton DSL |
| 编译栈 | Triton 3.6.0：TTIR / TTGIR（MLIR）→ LLVM IR → NVPTX → `ptxas` |
| 运行时 | PyTorch 2.11.0+cu128、CUDA Graph |
| 分析 | `triton.testing.do_bench` / `do_bench_cudagraph`、`cuobjdump -res-usage`、PTX 文本统计、`nvidia-smi` |
| 测试 | pytest |
| 硬件 | RTX 4080 SUPER（Ada，`sm_89`） |

## 编译流程与产物

```mermaid
flowchart LR
  P["@triton.jit<br/>Python kernel"] --> TTIR["TTIR<br/>块级张量，硬件无关"]
  TTIR -->|"ConvertTritonToTritonGPU<br/>AccelerateMatmul<br/>Pipeline"| TTGIR["TTGIR<br/>blocked / mma / shared<br/>布局 + 多级缓冲"]
  TTGIR --> LLIR["LLVM IR<br/>NVVM intrinsic"]
  LLIR -->|"NVPTX 后端"| PTX["PTX<br/>mma.sync / ldmatrix / cp.async"]
  PTX -->|"ptxas"| CUBIN["cubin<br/>寄存器 / 栈帧 / 共享内存"]
```

| 产物 | 看什么 | 怎么看 |
| :--- | :--- | :--- |
| `ttir` | `tt.load` / `tt.dot` 的块形状 | 文本 |
| `ttgir` | 布局（`#blocked` / `#mma` / `#shared`）、流水缓冲深度（`memdesc<N x ...>`） | 文本 |
| `ptx` | `cp.async`、`mma.sync`、`ldmatrix`、`shfl.sync` 条数 | `ir_inspector.py` 统计 |
| `cubin` | REG / STACK / SHARED | `cuobjdump -res-usage` |

`docs/ir/` 里放了几份有代表性的产物：`gemm_w4_s3.{ttir,ttgir,ptx}`、`gemm_s1_bm128.ttgir`（无流水）、`gemm_s3_bm128.ttgir`（3 级流水）。完整产物由 `ablation_ir.py` 生成到 `ir_artifacts/`，不入库。

## GEMM kernel 结构

```mermaid
flowchart LR
  A["pid → (pid_m, pid_n)<br/>GROUP_SIZE_M 分组发射"] --> B["K 循环<br/>cp.async 预取<br/>→ 共享内存多级缓冲<br/>ldmatrix → mma.sync m16n8k16"]
  B --> C["尾声（寄存器内）<br/>+ bias → ReLU → 转 fp16"]
  C --> D["写回显存一次"]
```

## 目录结构

```text
triton-kernel-opt/
├── src/triton_opt/
│   ├── softmax.py             # 单块融合 Softmax（N ≤ 8192）+ 两遍 Online Softmax
│   ├── fused_gemm.py          # FP16 GEMM：L2 分组 + Bias/ReLU 尾声；autotune 与固定参数两个入口
│   └── ir_inspector.py        # 导出五级产物、统计 cp.async、读取 cubin 栈帧
├── tests/                     # 29 个 pytest
├── benchmarks/
│   ├── bench_softmax.py       # Softmax 带宽对比
│   ├── bench_gemm.py          # GEMM 与尾声融合受控对比
│   ├── ablation_ir.py         # 流水级数 / 寄存器溢出 / L2 分组消融
│   ├── sweep_softmax_long.py  # 长序列：并发行数与 L2 复用
│   └── dump_*.py              # IR 与 Pass 日志导出
└── docs/ir/                   # 精选 ttir / ttgir / ptx 样例
```

## 运行

```bash
pip install -e ".[dev]"
pytest -q                                  # 29 项

python3 benchmarks/bench_softmax.py
python3 benchmarks/bench_gemm.py
python3 benchmarks/ablation_ir.py          # 产物写到 ir_artifacts/
python3 benchmarks/sweep_softmax_long.py
```

## 测试环境

- GPU：RTX 4080 SUPER（`sm_89`）
  - 80 个 SM；每 SM 65,536 个 32 位寄存器、最多 48 个 warp、100 KB 共享内存（单 block 最多 99 KB）
  - L2 64 MiB；GDDR6X 带宽 736 GB/s
- 峰值：FP16 Tensor Core（FP32 累加）每 SM 4 个 Tensor Core × 128 FLOP/clk
  - 公版 2550 MHz 对应 104.4 TFLOPS；
  - 本卡在每组测试结束后用 `nvidia-smi` 采样到的 SM 频率最高 2820 MHz，对应 115.5 TFLOPS。
- 软件：Ubuntu 24.04、Driver 595.99.02、Python 3.12、PyTorch 2.11.0+cu128、Triton 3.6.0
- 计时：
  - 默认 `do_bench`，每次迭代前清 L2，测的是冷缓存；
  - 512 / 1024 的 GEMM 单次只有几十 us，改用 `do_bench_cudagraph` 去掉 Python 启动开销，它不清 L2，属于热缓存；
  - 没有锁频，靠交错测量和取中位数降低频率漂移的影响。

## 性能结果

### 1. Softmax（M = 4096，FP16）

| N | 路径 | 朴素 5 个 kernel (us) | torch (us) | 本项目 (us) | 对比 torch | 有效带宽 GB/s（占 736） |
| --: | :-- | --: | --: | --: | --: | --: |
| 1024 | 单块 | 68.2 | 40.2 | 33.9 | 1.19× | 495.1（67.3%） |
| 2048 | 单块 | 120.0 | 71.3 | 60.8 | 1.17× | 551.8（75.0%） |
| 4096 | 单块 | 278.4 | 138.3 | 122.5 | 1.13× | 547.7（74.4%） |
| 8192 | 单块 | 878.7 | 246.2 | 230.2 | 1.07× | 582.9（79.2%） |
| 16384 | 两遍 | 1767.0 | 474.7 | 479.9 | 0.99× | 559.3（76.0%） |
| 32768 | 两遍 | 3567.9 | 935.1 | 900.7 | 1.04× | 596.0（81.0%） |
| 65536 | 两遍 | 7335.8 | 1839.1 | 1797.0 | 1.02× | 597.5（81.2%） |

- 有效带宽统一按最小流量 2MN（读一次、写一次）折算，方便横向比较。
- 两遍路径的默认参数：N = 16384 用 BLOCK_N = 2048、8 warps；N ≥ 32768 用 4096、32 warps（选取依据见分析 2）。

### 2. GEMM + 尾声融合（FP16 输入，FP32 累加）

| M=N=K | cuBLAS | Triton | cuBLAS + bias + relu（3 个 kernel） | Triton + 分开的 bias / relu | Triton 融合尾声 | 纯融合收益 | 对比 PyTorch |
| :-- | :-- | :-- | --: | --: | :-- | --: | --: |
| 512（CG） | 5.6 us / 48.0 TF | 8.1 us / 33.0 TF | 8.5 us | 11.0 us | 8.3 ± 0.0 us / 32.4 TF | 1.33× | 1.02× |
| 1024（CG） | 28.1 us / 76.5 TF | 28.2 us / 76.2 TF | 33.7 us | 33.8 us | 29.3 ± 0.1 us / 73.4 TF | 1.15× | 1.15× |
| 2048 | 213.2 us / 80.6 TF | 186.5 us / 92.1 TF | 231.3 us | 205.9 us | 186.7 ± 4.3 us / 92.0 TF | 1.10× | 1.24× |
| 4096 | 1437.0 us / 95.6 TF | 1345.8 us / 102.1 TF | 1550.0 us | 1471.7 us | 1342.0 ± 19.5 us / 102.4 TF | 1.10× | 1.15× |

- CG：用 CUDA Graph 计时（热缓存）。
- “纯融合收益”是同一个 Triton GEMM 核分开做尾声与融合尾声的对比，排除了 Triton 主核和 cuBLAS 本身的速度差。

### 3. 编译器消融（4096³）

**A. 软件流水级数**（128×128×32，`num_warps=8`）

| num_stages | ttgir 中的流水缓冲 | 报告的共享内存 | PTX cp.async 行数 | 寄存器 / 线程 | CTA / SM | 耗时 | TFLOPS |
| --: | :-- | :-- | --: | --: | --: | --: | --: |
| 1 | 无（8 + 8 KB 中转） | 32.0 KB | 0 | 128 | 2 | 1.714 ms | 80.2 |
| 2 | 1 × 16 KB | 32.0 KB | 14 | 128 | 2 | 1.509 ms | 91.1 |
| 3 | 2 × 16 KB | 32.0 KB | 20 | 156 | 1 | 1.461 ms | 94.0 |
| 4 | 3 × 16 KB | 48.0 KB | 26 | 156 | 1 | 1.455 ms | 94.4 |
| 5 | 4 × 16 KB | 64.0 KB | 32 | 156 | 1 | 1.459 ms | 94.2 |

- “PTX cp.async 行数”是 PTX 里所有含 `cp.async` 的静态指令行，包括拷贝本身和 commit / wait。例如 3 级时是 12 条拷贝加 8 条 commit / wait。
- CTA / SM 按寄存器推算：寄存器按每线程 8 个一组分配，每 SM 共 65,536 个。

**B. 寄存器、溢出与共享内存上限**

| 场景 | 配置 | 共享内存 | 寄存器 / 线程 | 每 CTA 寄存器 | CTA / SM | 溢出 | TFLOPS |
| :--- | :--- | :-- | --: | --: | --: | :-- | :-- |
| 基线 | 128×128×32，w=8，s=3 | 32 KB | 156 | 40,960 | 1 | 0 | 94.8 |
| warp 减半 | 128×128×32，w=4，s=3 | 32 KB | 252 | 32,768 | 2 | 0 | 99.0 |
| 超大 tile | 256×256×64，w=4，s=2 | 64 KB | 40 | 5,120 | 1 | 2722 word，栈帧 10,888 B | 2.3 |
| 超出共享内存上限 | 256×256×64，w=4，s=3 | 需要 128 KB | — | — | — | — | 编译期 `OutOfResources` |

- 基线和 warp 减半两行，每个 SM 上驻留的 warp 数都是 8。
- 基线这一行和表 A 里 3 级流水是同一个配置，两次测量分别是 94.8 和 94.0 TF，可以当作测量波动的参考。

`cuobjdump -res-usage` 核对超大 tile 那一行（`gemm_spill_256.cubin`）：

```text
Function _fused_gemm_body:
 REG:40 STACK:10888 SHARED:0 LOCAL:0 CONSTANT[0]:424 TEXTURE:0 SURFACE:0 SAMPLER:0
```

**C. L2 分组（`GROUP_SIZE_M=8` 对比行优先，交错测 5 轮取中位数）**

| 矩阵 | B 的大小 | B 能否留在 L2 | 行优先 (TF) | 分组 (TF) | 收益 |
| :-- | --: | :-- | --: | --: | --: |
| 4096² | 32 MiB | 能 | 94.2 | 94.4 | +0.2% |
| 8192² | 128 MiB | 不能 | 91.8 | 95.4 | +3.9% |
| 12288² | 288 MiB | 不能 | 78.7 | 96.7 | +22.9% |

## 关键问题与分析

<details>
<summary><b>1. 单块 Softmax：显存流量从 8MN 降到 2MN</b></summary>

- 朴素写法是 5 个 kernel（max、减、exp、sum、除），共读 5MN、写 3MN。
- 融合后一个 CTA 处理一整行：整行留在寄存器里做 max / sum 归约（PTX 中是 `shfl.sync.bfly`），只读一次、写一次。
- N ≤ 8192 时比 `torch.softmax` 快 1.07–1.19×，有效带宽 495–583 GB/s，达到峰值的 67–79%。

</details>

<details>
<summary><b>2. 长序列 Softmax：同时在处理的行太多，第二遍读被挤出 L2；限制驻留后反超 torch</b></summary>

- 现象：旧默认参数（BLOCK_N = 2048、8 warps）下，N = 16384 和 torch 持平（主表 0.99×），N = 32768 / 65536 分别慢 1.24× / 1.47×（下方扫描表 2048 / 8 两行）。
- 不是并行度问题：`grid = (M,)` 有 4096 个 CTA，是 SM 数的 51 倍。
- 用流量算一笔账：
  - 两遍算法每行读两次、写一次，名义流量 3MN；
  - torch 在 32K / 64K 上按 2MN 折算的有效带宽是 574–584 GB/s（主表），说明它实际的片外流量接近 2MN（行留在片上，或重读命中 L2）；
  - 旧默认参数在 65536 时慢 1.47×，接近 3MN / 2MN = 1.5 的上限，由此推断第二遍读基本都打到了显存；
  - 16384 时第二遍读能命中 L2：按 3MN 算的名义带宽是 3 × 4096 × 16384 × 2 B / 479.9 us = 839.0 GB/s，已经超过 736 GB/s 的显存上限。
- 原因：每 CTA 8 个 warp 时每 SM 能放 6 个 CTA，全卡约 480 行同时在处理。65536 时一行 128 KB，合计约 60 MiB，接近 64 MiB 的 L2，第一遍读进来的数据等不到第二遍就被挤出去。
- 验证：`sweep_softmax_long.py` 加大每 CTA 的 warp 数，让每 SM 驻留的 CTA 变少、同时在处理的行变少（M = 4096，FP16，节选 4 组配置）：

  | N | 配置（BLOCK_N / warps） | CTA / SM | 同时在处理的行 | 耗时 (us) | 2MN 有效带宽 (GB/s) | 3MN 名义带宽 (GB/s) | 对比 torch |
  | --: | :-- | --: | --: | --: | --: | --: | --: |
  | 32768 | `torch.softmax` | | | 930.3 | 577.1 | — | 1.00× |
  | 32768 | 2048 / 4 | 12 | 60 MiB | 1369.4 | 392.0 | 588.1 | 0.68× |
  | 32768 | 2048 / 8 | 6 | 30 MiB | 1150.5 | 466.6 | 700.0 | 0.81× |
  | 32768 | 2048 / 16 | 3 | 15 MiB | 934.3 | 574.6 | 861.9 | 1.00× |
  | 32768 | **4096 / 32** | 1 | 5 MiB | **899.8** | 596.7 | **895.0** | **1.03×** |
  | 65536 | `torch.softmax` | | | 1840.2 | 583.5 | — | 1.00× |
  | 65536 | 2048 / 4 | 12 | 120 MiB | 2850.2 | 376.7 | 565.1 | 0.65× |
  | 65536 | 2048 / 8 | 6 | 60 MiB | 2714.0 | 395.6 | 593.4 | 0.68× |
  | 65536 | 2048 / 16 | 3 | 30 MiB | 2233.0 | 480.9 | 721.3 | 0.82× |
  | 65536 | **4096 / 32** | 1 | 10 MiB | **1781.5** | 602.7 | **904.1** | **1.03×** |

  CTA / SM 是按每 SM 最多 48 个 warp 推出的上限，同时在处理的行 = 80 SM × CTA / SM × 每行字节数。

- 结论：
  - 同时在处理的行降到约 15 MiB 以内，耗时就追平 torch；
  - 4096 / 32 warps 时 3MN 名义带宽约 900 GB/s，超过 736 GB/s 的物理上限，说明第二遍读已经回到 L2 命中；
  - 据此，N ≥ 32768 的默认参数改为 BLOCK_N = 4096、32 warps。

</details>

<details>
<summary><b>3. 尾声融合：收益随矩阵变大而下降</b></summary>

- 同一个 Triton GEMM 核，把 bias / relu 分成两个额外 kernel，和在寄存器里做完再写回相比：512 快 1.33×，1024 快 1.15×，2048 / 4096 快 1.10×。
- 原因：主循环是 O(N³)，尾声只有 O(N²)，矩阵越大尾声占比越小。4096 上省掉约 130 us。
- 2048 / 4096 对 PyTorch 的 1.24× / 1.15× 里，还包含 autotune 针对这几个形状选出的主核比 cuBLAS 默认选核快的部分，不代表 Triton 普遍比 cuBLAS 快。

</details>

<details>
<summary><b>4. 软件流水：宁可只留 1 个 CTA，也要多级缓冲</b></summary>

- 1 级：PTX 里没有 `cp.async`，加载和计算串行，只有 80.2 TF。
- 2 级到 3 级：
  - 寄存器从每线程 128 个涨到 156 个，每 SM 从 2 个 CTA 降到 1 个；
  - 吞吐反而从 91.1 升到 94.0 TF。
  - 说明隐藏访存延迟主要靠单 CTA 内的多级缓冲，而不是多 CTA 并发。
- 3 级以后已经是 1 CTA / SM，共享内存从 32 KB 涨到 64 KB 不再影响驻留，吞吐持平。
- 1、2、3 级报告的共享内存都是 32 KB，但 1、2 级给 A、B 分块用的共享内存只有 16 KB。多出来的来自尾声的 `convert_layout`：128×128 的 fp16 结果要从 `#mma` 布局转成 `#blocked` 布局才能合并写回，中转需要 32 KB 共享内存。

</details>

<details>
<summary><b>5. warp 减半反而更快：每个 warp 的输出块更大，寄存器复用更高（表 B 前两行）</b></summary>

| | w = 8 | w = 4 |
| :--- | :--- | :--- |
| 寄存器 / 线程 | 156（按 160 分配） | 252（≤ 255，无溢出；按 256 分配） |
| 每 CTA 寄存器 | 40,960 | 32,768 |
| CTA / SM（驻留 warp） | 1（8 个） | 2（8 个） |
| `#mma` warpsPerCTA | [2, 4]，每 warp 算 64×32 | [2, 2]，每 warp 算 64×64 |
| TFLOPS | 94.8 | 99.0 |

两种配置驻留的 warp 数一样，区别在每个 warp 负责的输出块大了一倍，寄存器里的数据复用更高。

</details>

<details>
<summary><b>6. tile 开太大：寄存器溢出到 local memory，吞吐跌到 2.3 TF</b></summary>

- 256×256 的 FP32 累加器分给 128 个线程，每个线程光累加器就要 512 个寄存器，远超单线程 255 个的上限。
- `cuobjdump` 显示 REG:40、STACK:10888，正好等于 Triton 报告的 2722 个溢出 word × 4 B。LLVM IR 里没有 `alloca`，所以栈帧全部来自 `ptxas` 寄存器分配时的溢出。
- 累加器在 local memory 里来回搬，吞吐掉到 2.3 TF。
- 同一配置把流水加到 3 级，需要 2 × 64 KB = 128 KB 共享内存，超过单 block 99 KB 上限，编译期直接报 `OutOfResources`。

</details>

<details>
<summary><b>7. L2 分组：关键看 B 能不能留在 L2</b></summary>

- 行优先发射时，同一时刻 80 个 CTA 落在同一两行 tile 上，每算完一行 tile 都要把整张 B 读一遍。
- B 能留在 L2（4096，32 MiB）：分不分组都一样。
- B 留不住时，行优先的 B 重读量约为（N / 128）× B 的大小：

  | 矩阵 | B 重读量 | 按 736 GB/s 搬运约需 | 计算本身约需（按 96.7 TF） | 结果 |
  | :-- | --: | --: | --: | :-- |
  | 8192² | 约 8.6 GB | 约 11.7 ms | 约 11.4 ms | 两者相当，只慢 3.9% |
  | 12288² | 约 29 GB | 约 39 ms | 约 38 ms | 访存开始拖慢计算，慢 22.9% |

- `GROUP_SIZE_M=8` 让 8 行 tile 共用同一批 B 列块，B 的重读次数降到约 1/8。

</details>

## IR 对照：`ttir` → `ttgir`

摘自 `docs/ir/gemm_w4_s3.{ttir,ttgir}`（128×128×32，w=4，s=3）。

`ttir`：块级张量，没有 warp 和共享内存的概念。`triton-shared` 这类跨硬件方案就是在这一层对接 MLIR Linalg。

```mlir
%b_68   = tt.load %b_ptrs_52, %b_67, %cst : tensor<32x128x!tt.ptr<f16>>
%acc_69 = tt.dot %a_61, %b_68, %acc_53, inputPrecision = tf32 :
            tensor<128x32xf16> * tensor<32x128xf16> -> tensor<128x128xf32>
```

`inputPrecision = tf32` 是默认属性，只对 fp32 输入有意义，fp16 输入不受影响。

`ttgir`：经过 `ConvertTritonToTritonGPU`、`TritonGPUAccelerateMatmul`、`TritonGPUPipeline` 后带上了硬件布局。

```mlir
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma      = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
#shared1  = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
...
%b_125   = ttg.memdesc_index %b_47[%stage] : !ttg.memdesc<2x32x128xf16, #shared1, #smem, mutable> -> ...
%b_126   = ttg.local_load %b_125 : ... -> tensor<32x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
%acc_127 = tt.dot %a_124, %b_126, %arg11 : ... -> tensor<128x128xf32, #mma>
```

| 布局 | 含义 |
| :--- | :--- |
| `#blocked` | 全局读写的合并访存布局 |
| `#shared` | 共享内存中的预取缓冲，带 XOR swizzle 避免 bank 冲突；`memdesc<2x...>` 即 2 份缓冲 |
| `#mma` | 累加器直接以 Tensor Core 布局驻留在寄存器里，尾声的 Bias + ReLU 也在这个布局上完成 |

PTX 可以印证这个布局：

- `gemm_w4_s3.ptx` 中有 64 条 `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` 和 16 条 `ldmatrix`；
- 每个 warp 每个 K 步要算 (64/16) × (64/8) × (32/16) = 64 次 m16n8k16，与 PTX 中的 64 条正好对上；
- w=8 版本每 warp 算 64×32，PTX 里是 32 条。

## 已知局限

1. **没有改动 Triton 编译器本身。** 工作在 kernel 层和产物分析层，没有修改 Triton 的 C++ / MLIR Pass；导出的 `ttir` 也还没通过 `triton-shared` 接到 `mlir-linalg-opt` 跑通闭环。
2. **长序列参数只在 32K / 64K 上调过。** N ≥ 32768 默认用 BLOCK_N = 4096、32 warps；16384 仍用 2048 / 8 warps（和 torch 持平），没有逐个 N 调参。后续方向：
   - 一行能放进共享内存时（fp16 约 48K 以内）改成单遍，彻底省掉第二次读；
   - M 很小、CTA 数不够时，再把一行拆给多个 CTA 并行归约。
3. **显存流量和 L2 命中率是估算的。** 没装 Nsight Compute，没有直接采集 `dram__bytes`、L2 命中率；GPU 没有锁频，SM 频率是每组测完后用 `nvidia-smi` 采样的。
