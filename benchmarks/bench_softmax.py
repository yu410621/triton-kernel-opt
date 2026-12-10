import torch
import triton
from tabulate import tabulate
from triton_opt.softmax import naive_pytorch_softmax, online_softmax

PEAK_BW_GBS = 736.0  # RTX 4080 SUPER theoretical GDDR6X bandwidth (GB/s)


def run_bench():
    M = 4096
    col_sizes = [1024, 2048, 4096, 8192, 16384, 32768, 65536]
    rows = []

    for N in col_sizes:
        x = torch.randn((M, N), device="cuda", dtype=torch.float16)
        elem_bytes = x.element_size()

        ms_naive = triton.testing.do_bench(lambda: naive_pytorch_softmax(x))
        ms_torch = triton.testing.do_bench(lambda: torch.softmax(x, dim=-1))
        ms_ours = triton.testing.do_bench(lambda: online_softmax(x))

        # Effective BW: normalized against algorithmic minimum traffic (1 read + 1 write = 2MN).
        eff_bw_torch = 2.0 * M * N * elem_bytes / (ms_torch * 1e-3) / 1e9
        eff_bw_ours = 2.0 * M * N * elem_bytes / (ms_ours * 1e-3) / 1e9

        # Hardware BW: actual kernel memory traffic (2MN for single-block, 3MN for 2-pass chunked).
        hw_factor = 2.0 if N <= 8192 else 3.0
        hw_bw_ours = hw_factor * M * N * elem_bytes / (ms_ours * 1e-3) / 1e9

        rows.append([
            f"{M}x{N}",
            "Single(2MN)" if N <= 8192 else "Chunked(3MN)",
            f"{ms_naive * 1e3:.1f}",
            f"{ms_torch * 1e3:.1f}",
            f"{ms_ours * 1e3:.1f}",
            f"{ms_naive / ms_ours:.2f}x",
            f"{eff_bw_torch:.1f}",
            f"{eff_bw_ours:.1f}",
            f"{hw_bw_ours:.1f} ({hw_bw_ours / PEAK_BW_GBS * 100:.1f}%)",
        ])

    headers = [
        "Shape (FP16)", "Path", "Naive(us)", "Torch(us)", "Ours(us)",
        "Speedup vs Naive", "Torch EffBW", "Ours EffBW", "Ours HW_BW (%Peak)"
    ]
    print(tabulate(rows, headers=headers, tablefmt="github"))


if __name__ == "__main__":
    run_bench()
