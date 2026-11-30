import torch
import triton
import triton.language as tl


# =====================================================================
# 🔴【核心必掌握 1】未融合 PyTorch Softmax（共 5 步，面试必算 HBM 访存账）
# =====================================================================
def naive_pytorch_softmax(x: torch.Tensor) -> torch.Tensor:
    # 设输入 x 形状为 (M, N)：
    x_max = x.max(dim=-1, keepdim=True).values  # 1. 读 MN，写 M
    z = x - x_max                               # 2. 读 MN + M，写 MN
    num = torch.exp(z)                          # 3. 读 MN，写 MN
    den = num.sum(dim=-1, keepdim=True)         # 4. 读 MN，写 M
    return num / den                            # 5. 读 MN + M，写 MN
    # 合计：约 5MN 次读 + 3MN 次写 = 8MN 次慢速全局显存（HBM）访问！


# =====================================================================
# 🔴【核心必掌握 2】Triton 单块融合 Softmax Kernel（整行驻留片上寄存器）
# =====================================================================
@triton.jit
def _softmax_single_block_kernel(
    x_ptr,
    out_ptr,
    stride_xm,
    stride_om,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    # 1. SPMD 任务划分：第 row_idx 个线程块（Program）独占处理第 row_idx 行
    row_idx = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    # 2. 唯一一次 HBM 读取（1MN 读）：
    #    - 越界处 other 必须填 -inf（exp(-inf)=0，既不影响最大值也不影响求和；若填 0 会把全负数行的 max 污染成 0！）
    #    - 转为 fp32 计算，防止 fp16 下 exp() 精度损失或溢出
    row_x_ptr = x_ptr + row_idx * stride_xm
    x = tl.load(row_x_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)

    # 3. 全部在片上寄存器/SRAM 内完成归约与逐元素运算（零 HBM 读写！）
    x_minus_max = x - tl.max(x, axis=0)
    num = tl.exp(x_minus_max)
    out = num / tl.sum(num, axis=0)

    # 4. 唯一一次 HBM 写回（1MN 写）：转回输出张量的原始元素类型（如 fp16）
    row_out_ptr = out_ptr + row_idx * stride_om
    tl.store(row_out_ptr + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


# =====================================================================
# 🟢【样板包装代码 · 直接复制即可】主机端参数校验与启动配置
# =====================================================================
def single_block_softmax(x: torch.Tensor, return_kernel: bool = False):
    assert x.ndim == 2 and x.is_cuda, "Input must be a 2D CUDA tensor"
    M, N = x.shape
    BLOCK_SIZE = triton.next_power_of_2(N)
    if BLOCK_SIZE > 8192:
        raise ValueError(f"N={N} exceeds single-block limit (8192); use online_softmax")

    num_warps = 4
    if BLOCK_SIZE >= 2048:
        num_warps = 8
    if BLOCK_SIZE >= 4096:
        num_warps = 16

    out = torch.empty_like(x)
    compiled = _softmax_single_block_kernel[(M,)](
        x,
        out,
        x.stride(0),
        out.stride(0),
        N,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )
    return (out, compiled) if return_kernel else out