"""Supervised Fine-Tuning (SFT) for instruction alignment and ReAct format."""

from typing import Dict
import torch
import torch.nn as nn


def run_sft_step(
    model: nn.Module,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    grad_clip: float = 1.0,
) -> Dict[str, float]:
    """Execute a single SFT step optimizing for conversational and tool-use tokens."""
    model.train()
    optimizer.zero_grad()
    _, loss = model(input_ids, targets=targets)

    if loss is not None:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        return {"sft_loss": loss.item()}

    return {"sft_loss": 0.0}
