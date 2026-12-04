import pytest
import torch
from triton_opt.fused_gemm import fused_gemm, fused_gemm_fixed


@pytest.mark.parametrize("M,N,K", [(256, 256, 256), (512, 1024, 512), (777, 1233, 519)])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("fuse_relu", [False, True])
def test_fused_gemm_correctness(M, N, K, with_bias, fuse_relu):
    torch.manual_seed(0)
    a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
    b = torch.randn((K, N), device="cuda", dtype=torch.float16) * 0.1
    bias = torch.randn((N,), device="cuda", dtype=torch.float16) * 0.1 if with_bias else None

    ref = torch.matmul(a, b)
    if bias is not None:
        ref = ref + bias
    if fuse_relu:
        ref = torch.relu(ref)

    out_auto = fused_gemm(a, b, bias=bias, fuse_relu=fuse_relu)
    out_fix, _ = fused_gemm_fixed(a, b, bias=bias, fuse_relu=fuse_relu)

    torch.testing.assert_close(out_auto, ref, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(out_fix, ref, atol=2e-2, rtol=1e-2)
