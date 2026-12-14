import torch
import triton
import triton.language as tl


def naive_pytorch_softmax(x: torch.Tensor) -> torch.Tensor:
    """Unfused 5-op PyTorch baseline (~5MN reads + 3MN writes = 8MN HBM traffic)."""
    x_max = x.max(dim=-1, keepdim=True).values
    z = x - x_max
    num = torch.exp(z)
    den = num.sum(dim=-1, keepdim=True)
    return num / den


@triton.jit
def _softmax_single_block_kernel(
    x_ptr,
    out_ptr,
    stride_xm,
    stride_om,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    # Map one program instance per row so the entire row stays in registers/SRAM.
    row_idx = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    # Pad out-of-bounds lanes with -inf (exp(-inf) == 0) and upcast to fp32 for stability.
    row_x_ptr = x_ptr + row_idx * stride_xm
    x = tl.load(row_x_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)

    x_minus_max = x - tl.max(x, axis=0)
    num = tl.exp(x_minus_max)
    out = num / tl.sum(num, axis=0)

    row_out_ptr = out_ptr + row_idx * stride_om
    tl.store(row_out_ptr + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


def single_block_softmax(x: torch.Tensor, return_kernel: bool = False):
    """Single-block fused Softmax host launcher (2MN HBM traffic, N <= 8192)."""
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


@triton.jit
def _softmax_chunked_online_kernel(
    x_ptr,
    out_ptr,
    stride_xm,
    stride_om,
    n_cols,
    BLOCK_N: tl.constexpr,
):
    row_idx = tl.program_id(0)
    row_x_ptr = x_ptr + row_idx * stride_xm

    # Pass 1: streaming online reduction of row-wise global max (m_i) and normalizer (l_i).
    m_i = -float("inf")
    l_i = 0.0
    for start_n in range(0, n_cols, BLOCK_N):
        cols = start_n + tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        x_tile = tl.load(row_x_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)

        m_tile = tl.max(x_tile, axis=0)
        m_new = tl.maximum(m_i, m_tile)
        # Rescale running sum l_i by exp(m_i - m_new) whenever the running maximum updates.
        l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(x_tile - m_new), axis=0)
        m_i = m_new

    # Pass 2: normalize and store each tile using the exact row-wise m_i and l_i.
    row_out_ptr = out_ptr + row_idx * stride_om
    for start_n in range(0, n_cols, BLOCK_N):
        cols = start_n + tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        x_tile = tl.load(row_x_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
        out_tile = tl.exp(x_tile - m_i) / l_i
        tl.store(row_out_ptr + cols, out_tile.to(out_ptr.dtype.element_ty), mask=mask)


def online_softmax(
    x: torch.Tensor,
    chunk_threshold: int = 8192,
    block_n: int | None = None,
    num_warps: int | None = None,
) -> torch.Tensor:
    """Adaptive dispatcher: single-block path for N <= threshold, 2-pass online path otherwise.

    block_n / num_warps only affect the 2-pass path. num_warps sets how many CTAs fit on one SM,
    i.e. how many rows are in flight, which decides whether the pass-2 re-read still hits L2.
    Defaults (see benchmarks/sweep_softmax_long.py): N >= 32768 uses BLOCK_N=4096 with 32 warps
    (one CTA per SM, ~5-10 MiB of rows in flight); shorter rows keep BLOCK_N=2048 with 8 warps.
    """
    assert x.ndim == 2 and x.is_cuda, "Input must be a 2D CUDA tensor"
    M, N = x.shape
    if N <= chunk_threshold:
        return single_block_softmax(x)

    long_row = N >= 32768
    if block_n is None:
        block_n = 4096 if long_row else 2048
    if num_warps is None:
        num_warps = 32 if long_row else 8
    assert block_n > 0 and (block_n & (block_n - 1)) == 0, "block_n must be a power of 2"

    out = torch.empty_like(x)
    _softmax_chunked_online_kernel[(M,)](
        x,
        out,
        x.stride(0),
        out.stride(0),
        N,
        BLOCK_N=block_n,
        num_warps=num_warps,
    )
    return out
