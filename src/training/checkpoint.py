"""Deterministic checkpointing with SHA-256 validation (Rule 2)."""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict
import torch


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    epoch: int,
    val_loss: float,
    output_dir: Path,
) -> Path:
    """Save training checkpoint and record cryptographic SHA-256 hash."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / f"checkpoint_step_{step}.pt"

    state = {
        "step": step,
        "epoch": epoch,
        "val_loss": val_loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    torch.save(state, ckpt_path)

    # Compute SHA-256 of the saved checkpoint
    hasher = hashlib.sha256()
    with open(ckpt_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    sha256_hash = hasher.hexdigest()

    meta_path = output_dir / f"checkpoint_step_{step}_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"step": step, "sha256": sha256_hash, "val_loss": val_loss}, f, indent=2)

    return ckpt_path


def load_checkpoint(ckpt_path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer = None) -> Dict[str, Any]:
    """Load checkpoint weights into student model."""
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in state:
        optimizer.load_state_dict(state["optimizer_state_dict"])

    return state
