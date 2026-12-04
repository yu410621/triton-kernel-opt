import torch
import triton
from tabulate import tabulate
from triton_opt.fused_gemm import fused_gemm_fixed
from triton_opt.ir_inspector import inspect_and_dump
def bench_fixed(a, b, bias, **kwargs):
    M, K = a.shape
    _, N = b.shape
    _, ck = fused_gemm_fixed(a, b, bias=bias, fuse_relu=True, **kwargs)
    stats = inspect_and_dump(ck, out_dir="ir_artifacts", prefix=f"gemm_s{kwargs.get('num_stages', 3)}_bm{kwargs.get('BLOCK_M', 128)}")
    ms = triton.testing.do_bench(lambda: fused_gemm_fixed(a, b, bias=bias, fuse_relu=True, **kwargs))
    tflops = 2.0 * M * N * K / (ms * 1e-3) / 1e12
    return stats, ms, tflops
def main():
    S = 4096
    a = torch.randn((S, S), device="cuda", dtype=torch.float16)
    b = torch.randn((S, S), device="cuda", dtype=torch.float16)
    bias = torch.randn((S,), device="cuda", dtype=torch.float16)
    print("\n=== Ablation 1: Software Pipelining (num_stages) vs Shared Memory ===")
    rows1 = []
    for stages in [1, 2, 3, 4, 5]:
        stats, ms, tf = bench_fixed(
            a, b, bias, BLOCK_M=128, BLOCK_N=128, BLOCK_K=32, num_warps=8, num_stages=stages
        )
        rows1.append([stages, f"{stats.shared_bytes / 1024:.1f} KB", stats.n_regs, stats.n_spills, f"{ms:.3f} ms", f"{tf:.1f}"])
    print(tabulate(rows1, headers=["num_stages", "Shared Mem", "n_regs", "n_spills(B)", "Latency", "TFLOPS"], tablefmt="github"))
    print("\n=== Ablation 2: Register Spilling & Shared Memory Ceiling ===")
    configs2 = [
        ("Baseline (Zero Spill)", dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=32, num_warps=8, num_stages=3)),
        ("Mild Spill (Fewer Warps)", dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=32, num_warps=4, num_stages=3)),
        ("Heavy Spill (Huge Tile)", dict(BLOCK_M=256, BLOCK_N=256, BLOCK_K=64, num_warps=4, num_stages=2)),
        ("Exceed 99KB SRAM Limit", dict(BLOCK_M=256, BLOCK_N=256, BLOCK_K=64, num_warps=4, num_stages=3)),
    ]
    rows2 = []
    for label, cfg in configs2:
        try:
            stats, ms, tf = bench_fixed(a, b, bias, **cfg)
            rows2.append([label, f"{cfg['BLOCK_M']}x{cfg['BLOCK_N']}x{cfg['BLOCK_K']} (w={cfg['num_warps']}, s={cfg['num_stages']})",
                          f"{stats.shared_bytes / 1024:.1f} KB", stats.n_regs, stats.n_spills, f"{tf:.1f}"])
        except Exception as e:
            rows2.append([label, f"{cfg['BLOCK_M']}x{cfg['BLOCK_N']}x{cfg['BLOCK_K']} (w={cfg['num_warps']}, s={cfg['num_stages']})",
                          "> 99 KB", "N/A", "N/A", f"ERR: {type(e).__name__}"])
    print(tabulate(rows2, headers=["Case", "Config", "Shared Mem", "n_regs", "n_spills(B)", "TFLOPS / Status"], tablefmt="github"))
    print("\n=== Ablation 3: L2 Cache Swizzling (GROUP_SIZE_M=8 vs Row-Major) ===")
    rows3 = []
    for dim in [4096, 8192]:
        aa = torch.randn((dim, dim), device="cuda", dtype=torch.float16)
        bb = torch.randn((dim, dim), device="cuda", dtype=torch.float16)
        bi = torch.randn((dim,), device="cuda", dtype=torch.float16)
        _, _, tf_off = bench_fixed(aa, bb, bi, swizzle=False)
        _, _, tf_on = bench_fixed(aa, bb, bi, swizzle=True)
        rows3.append([f"{dim}x{dim}", f"{tf_off:.1f}", f"{tf_on:.1f}", f"{(tf_on / tf_off - 1) * 100:+.1f}%"])
    print(tabulate(rows3, headers=["Matrix Size", "No Swizzle (TF)", "Swizzle=8 (TF)", "Gain"], tablefmt="github"))
if __name__ == "__main__":
    main()
