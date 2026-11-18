"""Deterministic checkpointing with full RNG, optimizer, and data position state (Rule 2)."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import shutil
from typing import Any, Dict, Optional
import numpy as np
import torch


def compute_file_sha256(file_path: Path) -> str:
    """Compute cryptographic SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_current_rng_states() -> Dict[str, Any]:
    """Capture complete RNG state across Python, NumPy, PyTorch CPU, and CUDA."""
    states = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    return states


def set_current_rng_states(states: Dict[str, Any]) -> None:
    """Restore complete RNG state across Python, NumPy, PyTorch CPU, and CUDA."""
    if "python" in states and states["python"] is not None:
        random.setstate(states["python"])
    if "numpy" in states and states["numpy"] is not None:
        np.random.set_state(states["numpy"])
    if "torch" in states and states["torch"] is not None:
        torch.set_rng_state(states["torch"])
    if "cuda" in states and states["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(states["cuda"])


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    epoch: int,
    val_loss: float,
    output_dir: Path,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    data_position: Optional[Dict[str, Any]] = None,
    is_best: bool = False,
    registry_file: Optional[Path] = None,
) -> Path:
    """Save full training state and register cryptographic SHA-256 hash.

    Saves:
    - checkpoint_step_{step}.pt
    - checkpoint_last.pt
    - checkpoint_best.pt (if is_best is True)
    - Updates checkpoint_registry.json
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / f"checkpoint_step_{step}.pt"

    state = {
        "step": step,
        "epoch": epoch,
        "val_loss": val_loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None and hasattr(scheduler, "state_dict") else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None and hasattr(scaler, "state_dict") else None,
        "rng_states": get_current_rng_states(),
        "data_position": data_position or {"step": step, "epoch": epoch, "batch_idx": 0},
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    torch.save(state, ckpt_path)

    # Compute SHA-256 hash of the written checkpoint
    sha256_hash = compute_file_sha256(ckpt_path)

    # Update checkpoint_last.pt
    last_path = output_dir / "checkpoint_last.pt"
    shutil.copyfile(ckpt_path, last_path)

    # If best checkpoint, update checkpoint_best.pt
    if is_best:
        best_path = output_dir / "checkpoint_best.pt"
        shutil.copyfile(ckpt_path, best_path)

    # Metadata sidecar for the step checkpoint
    meta_path = output_dir / f"checkpoint_step_{step}_meta.json"
    meta_data = {
        "step": step,
        "epoch": epoch,
        "val_loss": val_loss,
        "sha256": sha256_hash,
        "file_name": ckpt_path.name,
        "is_best": is_best,
        "saved_at": state["saved_at"],
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_data, f, indent=2)

    # Update or create registry JSON
    reg_path = registry_file or (output_dir / "checkpoint_registry.json")
    registry = []
    if reg_path.exists():
        try:
            with open(reg_path, "r", encoding="utf-8") as rf:
                registry = json.load(rf)
        except Exception:
            registry = []

    registry.append(meta_data)
    with open(reg_path, "w", encoding="utf-8") as rf:
        json.dump(registry, rf, indent=2)

    return ckpt_path


def load_checkpoint(
    ckpt_path: Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    restore_rng: bool = True,
) -> Dict[str, Any]:
    """Load model, optimizer, scheduler, scaler and RNG state from checkpoint."""
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    model.load_state_dict(state["model_state_dict"])

    if optimizer is not None and state.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(state["optimizer_state_dict"])

    if scheduler is not None and state.get("scheduler_state_dict") is not None and hasattr(scheduler, "load_state_dict"):
        scheduler.load_state_dict(state["scheduler_state_dict"])

    if scaler is not None and state.get("scaler_state_dict") is not None and hasattr(scaler, "load_state_dict"):
        scaler.load_state_dict(state["scaler_state_dict"])

    if restore_rng and "rng_states" in state and state["rng_states"] is not None:
        set_current_rng_states(state["rng_states"])

    return {
        "step": state.get("step", 0),
        "epoch": state.get("epoch", 0),
        "val_loss": state.get("val_loss", float("inf")),
        "data_position": state.get("data_position", {}),
        "saved_at": state.get("saved_at", ""),
    }
