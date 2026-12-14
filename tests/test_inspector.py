import torch
import triton
import triton.language as tl
from triton_opt.ir_inspector import inspect_and_dump


@triton.jit
def _copy_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=mask), mask=mask)


def test_inspect_and_dump(tmp_path):
    x = torch.arange(32, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    compiled = _copy_kernel[(1,)](x, y, 32, BLOCK=32)

    assert torch.equal(x, y)
    stats = inspect_and_dump(compiled, out_dir=str(tmp_path), prefix="copy")
    assert stats.n_regs > 0
    assert stats.n_spills == 0
    assert stats.cubin_stack_bytes == 0
    assert stats.cp_async_count >= 0
    assert stats.shared_bytes >= 0
    for ext in ("ttir", "ttgir", "llir", "ptx", "cubin"):
        assert (tmp_path / f"copy.{ext}").is_file()
