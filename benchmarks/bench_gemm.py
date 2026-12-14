import subprocess
import statistics
import torch
import triton
from tabulate import tabulate
from triton_opt.fused_gemm import fused_gemm

# RTX 4080 SUPER: 80 SMs * 4 Tensor Cores/SM = 320 4th-Gen Tensor Cores.
# With FP32 accumulate, each Tensor Core executes 64 FP16 FMA (= 128 FLOPs) per clock -> 40,960 FLOPs/clock.
# At nominal 2550 MHz boost clock: 2550e6 * 40960 = 104.45 TFLOPS.
FLOPS_PER_CLOCK_FP16_TC = 80 * 4 * 128


def query_sm_clock_mhz() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=clocks.current.sm", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()[0]
        return int(out)
    except Exception:
        return 0


def bench_median_ms(fn, use_cudagraph: bool, rounds: int = 5) -> tuple[float, float]:
    fn()
    torch.cuda.synchronize()
    vals = []
    for _ in range(rounds):
        if use_cudagraph:
            ms = triton.testing.do_bench_cudagraph(fn, rep=100)
        else:
            ms = triton.testing.do_bench(fn, warmup=30, rep=150)
        vals.append(ms)
    return statistics.median(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)


def run_bench():
    torch.manual_seed(0)
    sizes = [512, 1024, 2048, 4096]
    rows = []
    observed_clocks = []

    for S in sizes:
        M = N = K = S
        a = torch.randn((M, K), device="cuda", dtype=torch.float16)
        b = torch.randn((K, N), device="cuda", dtype=torch.float16)
        bias = torch.randn((N,), device="cuda", dtype=torch.float16)

        # Trigger autotune once before timing
        _ = fused_gemm(a, b)
        _ = fused_gemm(a, b, bias=bias, fuse_relu=True)
        torch.cuda.synchronize()

        # Use CUDA Graph for small matrices (<=1024) to strip Python launch overhead
        use_cg = S <= 1024

        ms_cublas, _ = bench_median_ms(lambda: torch.matmul(a, b), use_cg)
        ms_triton, _ = bench_median_ms(lambda: fused_gemm(a, b), use_cg)
        ms_torch_epi, _ = bench_median_ms(lambda: torch.relu(torch.matmul(a, b) + bias), use_cg)
        # Controlled unfused baseline: same Triton GEMM kernel + separate PyTorch Bias & ReLU
        ms_triton_unfused_epi, _ = bench_median_ms(lambda: torch.relu(fused_gemm(a, b) + bias), use_cg)
        ms_triton_fused_epi, std_fused = bench_median_ms(
            lambda: fused_gemm(a, b, bias=bias, fuse_relu=True), use_cg
        )

        clk = query_sm_clock_mhz()
        if clk > 0:
            observed_clocks.append(clk)

        flops = 2.0 * M * N * K
        tf_cublas = flops / (ms_cublas * 1e-3) / 1e12
        tf_triton = flops / (ms_triton * 1e-3) / 1e12
        tf_fused = flops / (ms_triton_fused_epi * 1e-3) / 1e12

        rows.append([
            f"{S}x{S}x{S}" + (" (CG)" if use_cg else ""),
            f"{ms_cublas * 1e3:.1f} us ({tf_cublas:.1f} TF)",
            f"{ms_triton * 1e3:.1f} us ({tf_triton:.1f} TF)",
            f"{ms_torch_epi * 1e3:.1f} us",
            f"{ms_triton_unfused_epi * 1e3:.1f} us",
            f"{ms_triton_fused_epi * 1e3:.1f} ± {std_fused * 1e3:.1f} us ({tf_fused:.1f} TF)",
            f"{ms_triton_unfused_epi / ms_triton_fused_epi:.2f}x",
            f"{ms_torch_epi / ms_triton_fused_epi:.2f}x",
        ])

    if observed_clocks:
        max_clk = max(observed_clocks)
        dyn_peak_tf = max_clk * 1e6 * FLOPS_PER_CLOCK_FP16_TC / 1e12
        print(
            f"[GPU Clock] Observed active SM Boost Clock: {max_clk} MHz "
            f"(nominal 2550 MHz = 104.4 TF; @ {max_clk} MHz hardware peak = {dyn_peak_tf:.1f} TF)"
        )

    headers = [
        "M=N=K",
        "cuBLAS GEMM",
        "Triton GEMM",
        "cuBLAS+Bias+ReLU",
        "Triton+Unfused Epi",
        "Triton Fused Epi",
        "Pure Epi Gain",
        "vs PyTorch",
    ]
    print(tabulate(rows, headers=headers, tablefmt="github"))


if __name__ == "__main__":
    run_bench()
