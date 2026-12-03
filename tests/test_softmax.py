import pytest
import torch
from triton_opt.softmax import naive_pytorch_softmax, online_softmax, single_block_softmax
@pytest.mark.parametrize("M,N", [(4, 128), (7, 257), (16, 1024), (8, 3072), (8, 4096), (4, 5120)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_single_block_softmax(M, N, dtype):
    torch.manual_seed(0)
    x = torch.randn((M, N), device="cuda", dtype=dtype) - 5.0
    ref = torch.softmax(x.float(), dim=-1).to(dtype)
    out_naive = naive_pytorch_softmax(x.float()).to(dtype)
    out_triton = single_block_softmax(x)
    torch.testing.assert_close(out_naive, ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out_triton, ref, atol=1e-2, rtol=1e-2)
@pytest.mark.parametrize("M,N", [(8, 4096), (16, 16384), (8, 65536), (4, 131072)])
def test_online_softmax_adaptive_and_long_seq(M, N):
    torch.manual_seed(42)
    x = torch.randn((M, N), device="cuda", dtype=torch.float16) - 3.0
    ref = torch.softmax(x.float(), dim=-1).half()
    out = online_softmax(x)
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
