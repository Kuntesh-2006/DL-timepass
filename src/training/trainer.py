"""Pure PyTorch Transformer Trainer with audit-compliant metric logging and Rule 2/5 compliance."""

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.training.checkpoint import save_checkpoint
from src.training.logging import MetricLogger, MetricTag


@dataclass
class TrainerConfig:
    """Trainer hyperparameters and execution controls."""

    learning_rate: float = 6.0e-4
    min_learning_rate: float = 6.0e-5
    warmup_steps: int = 50
    max_steps: int = 200
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    gradient_accumulation_steps: int = 1
    log_interval_steps: int = 10
    eval_interval_steps: int = 50
    checkpoint_dir: str = "artifacts/checkpoints"
    device: str = "cpu"
    seed: int = 42
    metric_tag: MetricTag = "pilot"  # Enforces Rule 5 labeling (e.g. pilot / synthetic)


def configure_adamw_optimizer(
    model: nn.Module,
    lr: float = 6.0e-4,
    weight_decay: float = 0.1,
    betas: Tuple[float, float] = (0.9, 0.95),
    eps: float = 1.0e-8,
) -> torch.optim.AdamW:
    """Separate weight-decayable parameters (2D+ weights) from non-decayable (biases, norms)."""
    decay_params = []
    nodecay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() >= 2:
            decay_params.append(param)
        else:
            nodecay_params.append(param)

    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]

    return torch.optim.AdamW(optim_groups, lr=lr, betas=betas, eps=eps)


def get_cosine_lr(
    step: int,
    base_lr: float,
    min_lr: float,
    warmup_steps: int,
    max_steps: int,
) -> float:
    """Cosine learning rate schedule with linear warmup."""
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= max_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


class Trainer:
    """Audit-compliant training coordinator executing pretraining loops in plain PyTorch."""

    def __init__(
        self,
        model: nn.Module,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        config: Optional[TrainerConfig] = None,
        logger: Optional[MetricLogger] = None,
    ):
        self.config = config or TrainerConfig()
        self.device = torch.device(self.config.device if torch.cuda.is_available() or self.config.device == "cpu" else "cpu")
        self.model = model.to(self.device)
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader

        log_path = Path(self.config.checkpoint_dir) / "training_metrics.jsonl"
        self.logger = logger or MetricLogger(log_path)

        self.optimizer = configure_adamw_optimizer(
            self.model,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        torch.manual_seed(self.config.seed)

    def evaluate(self, max_eval_batches: Optional[int] = 10) -> Dict[str, float]:
        """Compute validation loss and perplexity on unseen evaluation data."""
        if self.val_dataloader is None:
            return {"val_loss": 0.0, "perplexity": 0.0}

        self.model.eval()
        total_loss = 0.0
        batches = 0

        with torch.no_grad():
            for batch in self.val_dataloader:
                if isinstance(batch, (tuple, list)):
                    input_ids, targets = batch[0].to(self.device), batch[1].to(self.device)
                else:
                    input_ids = batch.to(self.device)
                    targets = input_ids.clone()

                _, loss = self.model(input_ids, targets=targets)
                if loss is not None:
                    total_loss += loss.item()
                    batches += 1

                if max_eval_batches and batches >= max_eval_batches:
                    break

        avg_loss = total_loss / max(1, batches)
        perplexity = math.exp(min(avg_loss, 20.0))  # Cap to prevent overflow
        return {"val_loss": avg_loss, "val_perplexity": perplexity}

    def train(self) -> List[Dict[str, Any]]:
        """Run bounded pretraining loop with step-wise auditing and checkpointing."""
        self.model.train()
        history = []
        step = 0
        epoch = 0
        running_loss = 0.0
        accum_steps = self.config.gradient_accumulation_steps

        # Compute initial validation baseline
        val_res = self.evaluate(max_eval_batches=5)
        self.logger.log("val_loss_init", val_res["val_loss"], tag=self.config.metric_tag, step=0)
        self.logger.log("val_ppl_init", val_res["val_perplexity"], tag=self.config.metric_tag, step=0)

        t_start = time.time()
        tokens_processed = 0

        train_iter = iter(self.train_dataloader)

        while step < self.config.max_steps:
            try:
                batch = next(train_iter)
            except StopIteration:
                epoch += 1
                train_iter = iter(self.train_dataloader)
                batch = next(train_iter)

            if isinstance(batch, (tuple, list)):
                input_ids, targets = batch[0].to(self.device), batch[1].to(self.device)
            else:
                input_ids = batch.to(self.device)
                targets = input_ids.clone()

            # Autoregressive forward pass
            _, loss = self.model(input_ids, targets=targets)
            if loss is None:
                continue

            loss_scaled = loss / accum_steps
            loss_scaled.backward()
            running_loss += loss.item()
            tokens_processed += input_ids.numel()

            if (step + 1) % accum_steps == 0:
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)

                # Learning rate scheduling
                curr_lr = get_cosine_lr(
                    step,
                    base_lr=self.config.learning_rate,
                    min_lr=self.config.min_learning_rate,
                    warmup_steps=self.config.warmup_steps,
                    max_steps=self.config.max_steps,
                )
                for pg in self.optimizer.param_groups:
                    pg["lr"] = curr_lr

                self.optimizer.step()
                self.optimizer.zero_grad()

            step += 1

            # Logging interval
            if step % self.config.log_interval_steps == 0 or step == self.config.max_steps:
                avg_step_loss = running_loss / self.config.log_interval_steps
                running_loss = 0.0
                elapsed = max(1e-5, time.time() - t_start)
                tok_per_sec = tokens_processed / elapsed

                log_entry = {
                    "step": step,
                    "train_loss": avg_step_loss,
                    "learning_rate": curr_lr,
                    "tokens_per_sec": tok_per_sec,
                }
                history.append(log_entry)

                self.logger.log("train_loss", avg_step_loss, tag=self.config.metric_tag, step=step)
                self.logger.log("learning_rate", curr_lr, tag=self.config.metric_tag, step=step)
                self.logger.log("tokens_per_sec", tok_per_sec, tag=self.config.metric_tag, step=step)

            # Evaluation and checkpoint interval
            if step % self.config.eval_interval_steps == 0 or step == self.config.max_steps:
                val_eval = self.evaluate(max_eval_batches=5)
                self.logger.log("val_loss", val_eval["val_loss"], tag=self.config.metric_tag, step=step)
                self.logger.log("val_perplexity", val_eval["val_perplexity"], tag=self.config.metric_tag, step=step)

                # Save checkpoint with SHA-256 validation (Rule 2)
                ckpt_path = save_checkpoint(
                    model=self.model,
                    optimizer=self.optimizer,
                    step=step,
                    epoch=epoch,
                    val_loss=val_eval["val_loss"],
                    output_dir=Path(self.config.checkpoint_dir),
                )
                self.logger.log("checkpoint_saved", str(ckpt_path.name), tag=self.config.metric_tag, step=step)
                self.model.train()

        return history
