"""Deterministic seeding and runtime provenance helpers."""

from __future__ import annotations

import os
import random
import subprocess
from typing import Dict

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def resolve_device(device_pref: str = "auto") -> torch.device:
    """Resolve requested device string into a valid torch.device."""
    if device_pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_pref)


def get_git_commit_hash(repo_root: str | None = None) -> str:
    """Return short git commit hash or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def get_runtime_metadata(seed: int, device: torch.device) -> Dict[str, str]:
    """Collect reproducible run metadata for structured logging."""
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    return {
        "seed": str(seed),
        "device": str(device),
        "hardware": gpu_name,
        "torch_version": torch.__version__,
        "git_commit": get_git_commit_hash(),
    }
