import torch
import triton
from tabulate import tabulate
from triton_opt.fused_gemm import fused_gemm
PEAK_TFLOPS_FP32_ACC = 104.4  # RTX 4080 SUPER FP16 Tensor Core w/ FP32 accumulate
def run_bench():
    sizes = [512, 1024, 2048, 4096]
    rows = []
    for S in sizes:
        M = N = K = S
        a = torch.randn((M, K), device="cuda", dtype=torch.float16)
        b = torch.randn((K, N), device="cuda", dtype=torch.float16)
        bias = torch.randn((N,), device="cuda", dtype=torch.float16)
        # 场景 1：纯 GEMM vs cuBLAS
        ms_cublas = triton.testing.do_bench(lambda: torch.matmul(a, b))
        ms_triton = triton.testing.do_bench(lambda: fused_gemm(a, b))
        # 场景 2：GEMM + Bias + ReLU（cuBLAS 算完还要再跑两次读写显存的逐元素算子 vs 我们寄存器内一次融合）
        ms_torch_epilogue = triton.testing.do_bench(lambda: torch.relu(torch.matmul(a, b) + bias))
        ms_triton_epilogue = triton.testing.do_bench(lambda: fused_gemm(a, b, bias=bias, fuse_relu=True))
        # 🔴【核心公式必懂】：矩阵乘总浮点运算次数 = 2 * M * N * K（每个输出元素 K 次乘 + K 次加）
        flops = 2.0 * M * N * K
        tflops_cublas = flops / (ms_cublas * 1e-3) / 1e12
        tflops_triton = flops / (ms_triton * 1e-3) / 1e12
        tflops_torch_epi = flops / (ms_torch_epilogue * 1e-3) / 1e12
        tflops_triton_epi = flops / (ms_triton_epilogue * 1e-3) / 1e12
        rows.append([
            f"{S}x{S}x{S}",
            f"{tflops_cublas:.1f}",
            f"{tflops_triton:.1f} ({tflops_triton / tflops_cublas * 100:.1f}%)",
            f"{ms_torch_epilogue * 1e3:.1f} us ({tflops_torch_epi:.1f} TF)",
            f"{ms_triton_epilogue * 1e3:.1f} us ({tflops_triton_epi:.1f} TF)",
            f"{ms_torch_epilogue / ms_triton_epilogue:.2f}x",
        ])
    headers = [
        "M=N=K", "cuBLAS (TF)", "Triton GEMM (%cuBLAS)",
        "PyTorch MatMul+Bias+ReLU", "Triton Epilogue Fused", "Fused Speedup"
    ]
    print(tabulate(rows, headers=headers, tablefmt="github"))
if __name__ == "__main__":
    run_bench()
