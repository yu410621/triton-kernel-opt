import torch
from triton_opt.ir_inspector import inspect_and_dump
from triton_opt.softmax import single_block_softmax
x = torch.randn((16, 1024), device="cuda", dtype=torch.float16)
_, compiled = single_block_softmax(x, return_kernel=True)
stats = inspect_and_dump(compiled, out_dir="ir_artifacts", prefix="softmax_single")
print("Compile stats:", stats)
