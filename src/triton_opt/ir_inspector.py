from dataclasses import dataclass
from pathlib import Path

@dataclass
class KernelCompileStats:
    name: str
    n_regs: int
    n_spills: int
    shared_bytes: int

def inspect_and_dump(compiled_kernel, out_dir: str | None = None, prefix: str = "kernel") -> KernelCompileStats:
    shared_bytes = getattr(compiled_kernel.metadata, "shared", 0)
    stats = KernelCompileStats(
        name=prefix,
        n_regs=compiled_kernel.n_regs,
        n_spills=compiled_kernel.n_spills,
        shared_bytes=shared_bytes,
    )
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for stage in ("ttir", "ttgir", "llir", "ptx"):
            if stage in compiled_kernel.asm:
                (out / f"{prefix}.{stage}").write_text(compiled_kernel.asm[stage], encoding="utf-8")
    return stats
