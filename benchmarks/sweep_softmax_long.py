"""Long-row Softmax: check whether the pass-2 re-read of the 2-pass kernel still hits L2.

The 2-pass chunked kernel reads each row twice and writes it once (3MN bytes). When too many
rows are in flight at the same time (CTAs per SM x SMs x row bytes is close to the L2 size),
a row is evicted from L2 before pass 2 reads it again, so pass 2 goes to DRAM.

More warps per CTA -> fewer CTAs per SM -> fewer rows in flight -> pass 2 should hit L2 again.
This script sweeps BLOCK_N / num_warps and prints an upper-bound estimate of the in-flight
working set next to the measured time.
"""
import torch
import triton
from tabulate import tabulate
from triton_opt.softmax import online_softmax

CONFIGS = [(2048, 4), (2048, 8), (2048, 16), (4096, 16), (4096, 32), (8192, 32)]


def main():
    torch.manual_seed(0)
    props = torch.cuda.get_device_properties(0)
    num_sms = props.multi_processor_count
    max_warps_per_sm = getattr(props, "max_threads_per_multi_processor", 1536) // 32
    l2_mib = props.L2_cache_size / 2**20
    print(f"[GPU] {props.name}: {num_sms} SMs, {max_warps_per_sm} warps/SM max, L2 {l2_mib:.0f} MiB")

    M = 4096
    rows = []
    for N in (32768, 65536):
        x = torch.randn((M, N), device="cuda", dtype=torch.float16)
        ref = torch.softmax(x.float(), dim=-1).half()
        bytes_2mn = 2.0 * M * N * x.element_size()
        row_bytes = N * x.element_size()

        ms_torch = triton.testing.do_bench(lambda: torch.softmax(x, dim=-1), warmup=30, rep=150)
        rows.append([f"{M}x{N}", "torch.softmax", "-", "-", f"{ms_torch * 1e3:.1f}",
                     f"{bytes_2mn / (ms_torch * 1e-3) / 1e9:.1f}", "1.00x"])

        for block_n, num_warps in CONFIGS:
            out = online_softmax(x, block_n=block_n, num_warps=num_warps)
            torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
            ms = triton.testing.do_bench(
                lambda: online_softmax(x, block_n=block_n, num_warps=num_warps), warmup=30, rep=150
            )
            # Upper bound: assume only the warp limit caps CTAs per SM (registers / smem are small here).
            ctas_per_sm = max(1, max_warps_per_sm // num_warps)
            in_flight_mib = num_sms * ctas_per_sm * row_bytes / 2**20
            rows.append([
                f"{M}x{N}",
                f"BLOCK_N={block_n}, warps={num_warps}",
                ctas_per_sm,
                f"{in_flight_mib:.0f}",
                f"{ms * 1e3:.1f}",
                f"{bytes_2mn / (ms * 1e-3) / 1e9:.1f}",
                f"{ms_torch / ms:.2f}x",
            ])
        del x, ref

    print(tabulate(
        rows,
        headers=["Shape (FP16)", "Kernel", "CTA/SM (<=)", "In-flight rows (MiB, <=)",
                 "Time (us)", "EffBW 2MN (GB/s)", "vs Torch"],
        tablefmt="github",
    ))


if __name__ == "__main__":
    main()
