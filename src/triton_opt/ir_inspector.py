from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
import tempfile
import triton


@dataclass
class KernelCompileStats:
    name: str
    n_regs: int
    n_spills: int
    shared_bytes: int
    cp_async_count: int = 0
    cubin_stack_bytes: int = 0


def _query_cubin_stack_bytes(cubin_bytes: bytes) -> int:
    cuobjdump = Path(triton.__file__).parent / "backends" / "nvidia" / "bin" / "cuobjdump"
    if not cuobjdump.is_file():
        return 0
    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(cubin_bytes)
        f.flush()
        out = subprocess.check_output([str(cuobjdump), "-res-usage", f.name], text=True)
    m = re.search(r"STACK:(\d+)", out)
    return int(m.group(1)) if m else 0


def inspect_and_dump(compiled_kernel, out_dir: str | None = None, prefix: str = "kernel") -> KernelCompileStats:
    shared_bytes = getattr(compiled_kernel.metadata, "shared", 0)
    ptx_text = compiled_kernel.asm.get("ptx", "")
    cp_async_count = sum(1 for line in ptx_text.splitlines() if "cp.async" in line)
    cubin_bytes = compiled_kernel.asm.get("cubin", b"")
    stack_bytes = _query_cubin_stack_bytes(cubin_bytes) if cubin_bytes else 0

    stats = KernelCompileStats(
        name=prefix,
        n_regs=compiled_kernel.n_regs,
        n_spills=compiled_kernel.n_spills,
        shared_bytes=shared_bytes,
        cp_async_count=cp_async_count,
        cubin_stack_bytes=stack_bytes,
    )
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for stage in ("ttir", "ttgir", "llir", "ptx"):
            if stage in compiled_kernel.asm:
                (out / f"{prefix}.{stage}").write_text(compiled_kernel.asm[stage], encoding="utf-8")
        if cubin_bytes:
            (out / f"{prefix}.cubin").write_bytes(cubin_bytes)
    return stats
