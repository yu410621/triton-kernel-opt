import torch
import triton
from tabulate import tabulate
from triton_opt.softmax import naive_pytorch_softmax, online_softmax

PEAK_BW_GBS = 736.0  # RTX 4080 SUPER theoretical GDDR6X bandwidth (GB/s)


def run_bench():
    torch.manual_seed(0)
    M = 4096
    col_sizes = [1024, 2048, 4096, 8192, 16384, 32768, 65536]
    rows = []

    for N in col_sizes:
        x = torch.randn((M, N), device="cuda", dtype=torch.float16)
        elem_bytes = x.element_size()

        # Use do_bench (which flushes L2 cache between iterations) to measure cold HBM traffic.
        ms_naive = triton.testing.do_bench(lambda: naive_pytorch_softmax(x), warmup=30, rep=150)
        ms_torch = triton.testing.do_bench(lambda: torch.softmax(x, dim=-1), warmup=30, rep=150)
        ms_ours = triton.testing.do_bench(lambda: online_softmax(x), warmup=30, rep=150)

        # Effective BW: normalized against algorithmic minimum traffic (1 read + 1 write = 2MN).
        eff_bw_torch = 2.0 * M * N * elem_bytes / (ms_torch * 1e-3) / 1e9
        eff_bw_ours = 2.0 * M * N * elem_bytes / (ms_ours * 1e-3) / 1e9

        # Nominal 2MN/3MN BW: assumes 2MN DRAM bytes for single-block and 3MN for 2-pass chunked.
        # Note: when working set partially fits in 64MB L2 (e.g. 4096x16384 = 128MB), Pass 2 hits L2
        # so nominal 3MN/t can exceed the 736 GB/s off-chip GDDR6X limit.
        hw_factor = 2.0 if N <= 8192 else 3.0
        nom_bw_ours = hw_factor * M * N * elem_bytes / (ms_ours * 1e-3) / 1e9

        rows.append([
            f"{M}x{N}",
            "Single(2MN)" if N <= 8192 else "Chunked(3MN)",
            f"{ms_naive * 1e3:.1f}",
            f"{ms_torch * 1e3:.1f}",
            f"{ms_ours * 1e3:.1f}",
            f"{ms_torch / ms_ours:.2f}x",
            f"{eff_bw_torch:.1f}",
            f"{eff_bw_ours:.1f} ({eff_bw_ours / PEAK_BW_GBS * 100:.1f}%)",
            f"{nom_bw_ours:.1f}",
        ])

    headers = [
        "Shape (FP16)", "Path", "Naive(us)", "Torch(us)", "Ours(us)",
        "vs Torch", "Torch EffBW", "Ours EffBW (%736GB/s)", "Nominal 2/3MN BW"
    ]
    print(tabulate(rows, headers=headers, tablefmt="github"))


if __name__ == "__main__":
    run_bench()
