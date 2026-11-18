"""Pretraining execution loop in pure PyTorch."""

from typing import Dict
import torch
import torch.nn as nn


def run_pretrain_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 1.0,
) -> Dict[str, float]:
    """Execute a single pretraining epoch with gradient clipping."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch in dataloader:
        if isinstance(batch, (tuple, list)):
            input_ids, targets = batch[0].to(device), batch[1].to(device)
        else:
            input_ids = batch.to(device)
            targets = input_ids.clone()

        optimizer.zero_grad()
        _, loss = model(input_ids, targets=targets)

        if loss is not None:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1

    avg_loss = total_loss / max(num_batches, 1)
    return {"train_loss": avg_loss, "batches_processed": num_batches}
