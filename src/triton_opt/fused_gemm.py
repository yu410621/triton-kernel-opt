import torch
import triton
import triton.language as tl


# =====================================================================
# 🔴【核心必掌握 4】2D 分块矩阵乘 + L2 Swizzling + Epilogue 寄存器融合核心体
# =====================================================================
@triton.jit
def _fused_gemm_body(
    a_ptr, b_ptr, c_ptr, bias_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    SWIZZLE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    FUSE_RELU: tl.constexpr,
):
    # --- 第 1 段：二维块坐标计算与 L2 Cache 分组重排（Swizzling）---
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    if SWIZZLE:
        # 将连续的 Program 排成 GROUP_SIZE_M 行的小组，使相邻 SM 共享相同的 A 行块与 B 列块，提升 L2 命中率
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
    else:
        # 朴素行优先排布（一次扫完一整行 N 个块，导致 B 列块不断换入换出冲刷 L2 Cache）
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n

    # --- 第 2 段：K 维主循环分块累加（Tensor Core 计算核心）---
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    # 累加器必须用 fp32 驻留寄存器，防止大 K 维乘加精度损失与上溢
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_rem = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_rem), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_rem) & (offs_n[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # --- 第 3 段：Epilogue 寄存器级尾声融合（acc 尚未写回慢速 HBM！）---
    # HAS_BIAS / FUSE_RELU 均为 tl.constexpr 编译期常量，关闭时零运行时分支开销
    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
        acc = acc + bias[None, :]  # 1D 偏置沿行广播加到 2D 累加器
    if FUSE_RELU:
        acc = tl.maximum(acc, 0.0)

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)


# =====================================================================
# 🟢【样板配置与封装代码 · 直接复制即可】Autotune 包装器与双入口 API
# =====================================================================
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=8),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=5, num_warps=2),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def _fused_gemm_autotuned_kernel(
    a_ptr, b_ptr, c_ptr, bias_ptr,
    M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr, SWIZZLE: tl.constexpr,
    HAS_BIAS: tl.constexpr, FUSE_RELU: tl.constexpr,
):
    _fused_gemm_body(
        a_ptr, b_ptr, c_ptr, bias_ptr, M, N, K,
        stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
        BLOCK_M, BLOCK_N, BLOCK_K, GROUP_SIZE_M, SWIZZLE, HAS_BIAS, FUSE_RELU,
    )


def fused_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None = None,
    fuse_relu: bool = False,
) -> torch.Tensor:
    """Autotuned FP16 GEMM with optional 1D bias broadcast and ReLU epilogue."""
    assert a.ndim == 2 and b.ndim == 2 and a.shape[1] == b.shape[0]
    assert a.dtype == torch.float16 and b.dtype == torch.float16
    M, K = a.shape
    _, N = b.shape
    if bias is not None:
        assert bias.ndim == 1 and bias.shape[0] == N

    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)
    _fused_gemm_autotuned_kernel[grid](
        a, b, c, bias, M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        SWIZZLE=True,
        HAS_BIAS=(bias is not None),
        FUSE_RELU=fuse_relu,
    )
    return c


def fused_gemm_fixed(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None = None,
    fuse_relu: bool = False,
    *,
    BLOCK_M: int = 128,
    BLOCK_N: int = 128,
    BLOCK_K: int = 32,
    GROUP_SIZE_M: int = 8,
    swizzle: bool = True,
    num_warps: int = 8,
    num_stages: int = 3,
):
    """Fixed-config entry point for compiler IR / resource ablation experiments."""
    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
    compiled = _fused_gemm_body[grid](
        a, b, c, bias, M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        GROUP_SIZE_M=GROUP_SIZE_M,
        SWIZZLE=swizzle,
        HAS_BIAS=(bias is not None),
        FUSE_RELU=fuse_relu,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return c, compiled