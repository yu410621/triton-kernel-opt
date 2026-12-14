from pathlib import Path
import subprocess
import torch
import triton
from tabulate import tabulate
from triton_opt.fused_gemm import fused_gemm_fixed
from triton_opt.ir_inspector import inspect_and_dump


def bench_fixed(a, b, bias, tag: str = "gemm", **kwargs):
    M, K = a.shape
    _, N = b.shape
    _, ck = fused_gemm_fixed(a, b, bias=bias, fuse_relu=True, **kwargs)
    stats = inspect_and_dump(ck, out_dir="ir_artifacts", prefix=tag)
    ms = triton.testing.do_bench(
        lambda: fused_gemm_fixed(a, b, bias=bias, fuse_relu=True, **kwargs),
        warmup=40,
        rep=200,
    )
    tflops = 2.0 * M * N * K / (ms * 1e-3) / 1e12
    return stats, ms, tflops


def main():
    torch.manual_seed(0)
    S = 4096
    a = torch.randn((S, S), device="cuda", dtype=torch.float16)
    b = torch.randn((S, S), device="cuda", dtype=torch.float16)
    bias = torch.randn((S,), device="cuda", dtype=torch.float16)

    print("\n=== Ablation 1: Software Pipelining (num_stages) & PTX cp.async Count ===")
    rows1 = []
    for stages in [1, 2, 3, 4, 5]:
        stats, ms, tf = bench_fixed(
            a, b, bias,
            tag=f"gemm_s{stages}_bm128",
            BLOCK_M=128, BLOCK_N=128, BLOCK_K=32, num_warps=8, num_stages=stages,
        )
        rows1.append([
            stages,
            f"{stats.shared_bytes / 1024:.1f} KB",
            stats.cp_async_count,
            stats.n_regs,
            stats.cubin_stack_bytes,
            f"{ms:.3f} ms",
            f"{tf:.1f}",
        ])
    print(tabulate(
        rows1,
        headers=["num_stages", "Shared Mem", "PTX cp.async", "n_regs", "Stack Frame(B)", "Latency", "TFLOPS"],
        tablefmt="github",
    ))

    print("\n=== Ablation 2: Register Pressure, cubin Stack Spill & 99KB Shared Mem Limit ===")
    configs2 = [
        ("Baseline (1 CTA/SM, 8 warps)", "gemm_w8_s3", dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=32, num_warps=8, num_stages=3)),
        ("Fewer Warps (2 CTA/SM, 8 warps)", "gemm_w4_s3", dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=32, num_warps=4, num_stages=3)),
        ("Heavy Spill (Huge Tile)", "gemm_spill_256", dict(BLOCK_M=256, BLOCK_N=256, BLOCK_K=64, num_warps=4, num_stages=2)),
        ("Exceed 99KB SRAM Limit", "gemm_oom_256", dict(BLOCK_M=256, BLOCK_N=256, BLOCK_K=64, num_warps=4, num_stages=3)),
    ]
    rows2 = []
    for label, tag, cfg in configs2:
        cfg_str = f"{cfg['BLOCK_M']}x{cfg['BLOCK_N']}x{cfg['BLOCK_K']} (w={cfg['num_warps']}, s={cfg['num_stages']})"
        try:
            stats, ms, tf = bench_fixed(a, b, bias, tag=tag, **cfg)
            rows2.append([
                label,
                cfg_str,
                f"{stats.shared_bytes / 1024:.1f} KB",
                stats.n_regs,
                stats.n_spills,
                f"{stats.cubin_stack_bytes} B",
                f"{tf:.1f}",
            ])
        except Exception as e:
            rows2.append([label, cfg_str, "> 99 KB", "N/A", "N/A", "N/A", f"ERR: {type(e).__name__}"])
    print(tabulate(
        rows2,
        headers=["Case", "Config", "Shared Mem", "n_regs", "n_spills(words)", "cubin STACK", "TFLOPS / Status"],
        tablefmt="github",
    ))

    cuobjdump = Path(triton.__file__).parent / "backends" / "nvidia" / "bin" / "cuobjdump"
    spill_cubin = Path("ir_artifacts/gemm_spill_256.cubin")
    if cuobjdump.is_file() and spill_cubin.is_file():
        res = subprocess.check_output([str(cuobjdump), "-res-usage", str(spill_cubin)], text=True).strip()
        print(f"\n[cuobjdump -res-usage {spill_cubin}]\n{res}")

    print("\n=== Ablation 3: L2 Cache Swizzling (GROUP_SIZE_M=8 vs Row-Major, Interleaved) ===")
    rows3 = []
    for dim in [4096, 8192, 12288]:
        ab_mb = 2 * (dim * dim * 2) / (1024 * 1024)
        aa = torch.randn((dim, dim), device="cuda", dtype=torch.float16)
        bb = torch.randn((dim, dim), device="cuda", dtype=torch.float16)
        bi = torch.randn((dim,), device="cuda", dtype=torch.float16)
        # Warmup and interleave 5 rounds to reduce boost-clock drift between off/on
        off_samples, on_samples = [], []
        for _ in range(5):
            ms_off = triton.testing.do_bench(
                lambda: fused_gemm_fixed(aa, bb, bias=bi, fuse_relu=True, swizzle=False),
                warmup=20, rep=80,
            )
            ms_on = triton.testing.do_bench(
                lambda: fused_gemm_fixed(aa, bb, bias=bi, fuse_relu=True, swizzle=True),
                warmup=20, rep=80,
            )
            off_samples.append(2.0 * (dim ** 3) / (ms_off * 1e-3) / 1e12)
            on_samples.append(2.0 * (dim ** 3) / (ms_on * 1e-3) / 1e12)
        off_med = sorted(off_samples)[len(off_samples) // 2]
        on_med = sorted(on_samples)[len(on_samples) // 2]
        rows3.append([f"{dim}x{dim} (A+B={ab_mb:.0f}MB)", f"{off_med:.1f}", f"{on_med:.1f}", f"{(on_med / off_med - 1) * 100:+.1f}%"])
    print(tabulate(rows3, headers=["Matrix Size", "No Swizzle (TF)", "Swizzle=8 (TF)", "Gain"], tablefmt="github"))


if __name__ == "__main__":
    main()
