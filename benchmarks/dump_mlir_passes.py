import torch
from triton_opt.fused_gemm import fused_gemm_fixed
a = torch.randn((512, 512), device="cuda", dtype=torch.float16)
b = torch.randn((512, 512), device="cuda", dtype=torch.float16)
bias = torch.randn((512,), device="cuda", dtype=torch.float16)
fused_gemm_fixed(a, b, bias=bias, fuse_relu=True, BLOCK_M=128, BLOCK_N=128, BLOCK_K=32, num_warps=8, num_stages=3)
