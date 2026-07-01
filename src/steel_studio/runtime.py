"""Runtime helpers: GPU selection and YAML config loading.

The workstation has two CUDA GPUs (GTX 1070 Ti 8GB + RTX 3080 10GB). `resolve_device`
defaults to the largest-memory device so heavy jobs land on the 3080.
"""
from __future__ import annotations

from pathlib import Path

import yaml


def resolve_device(requested: str = "auto") -> str | int:
    """"auto" → CUDA index with largest total memory, else "cpu". Explicit values pass through."""
    if requested != "auto":
        return requested
    try:
        import torch
    except ImportError:
        return "cpu"
    if not torch.cuda.is_available():
        return "cpu"
    best_idx, best_mem = 0, -1
    for i in range(torch.cuda.device_count()):
        mem = torch.cuda.get_device_properties(i).total_memory
        if mem > best_mem:
            best_idx, best_mem = i, mem
    return best_idx


def load_yaml(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
