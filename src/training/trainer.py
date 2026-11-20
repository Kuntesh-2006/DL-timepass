"""Comprehensive Trainer in pure PyTorch with audit logging, mixed precision, and exact resumption."""

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn

from src.model.generation import generate_tokens
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.dataset import ResumableShardDataLoader
from src.training.logging import TrainingRunLogger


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
    save_checkpoint_steps: int = 100
    checkpoint_dir: str = "artifacts/checkpoints"
    device: str = "cpu"
    seed: int = 42
    precision: str = "fp32"  # "fp32", "fp16", or "bf16"
    torch_compile: bool = False
    metric_tag: str = "pilot"  # "pilot", "smoke", "final"
    early_stopping_patience: int = 5
    lr_reduce_patience: int = 2
    lr_reduce_factor: float = 0.5
    min_delta: float = 0.005
    probe_prompts: List[str] = field(
        default_factory=lambda: [
            "Supervised learning algorithms optimize",
            "The gradient of cross-entropy loss with respect to",
            "Regularization techniques such as weight decay",
        ]
    )
    dataset_version: str = "v1.2-ingested"
    tokenizer_version: str = "bpe_16k"
    energy_or_cost: str = "0.0 kWh (pilot/unmeasured)"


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
        train_loader: Optional[Any] = None,
        val_loader: Optional[Any] = None,
        config: Optional[TrainerConfig] = None,
        tokenizer: Optional[Any] = None,
        run_id: Optional[str] = None,
        train_dataloader: Optional[Any] = None,
        val_dataloader: Optional[Any] = None,
    ):
        self.config = config or TrainerConfig()
        self.run_id = run_id or f"run_{int(time.time())}"

        # Resolve device
        target_device = self.config.device
        if target_device == "cuda" and not torch.cuda.is_available():
            target_device = "cpu"
        self.device = torch.device(target_device)
        self.model = model.to(self.device)

        if self.config.torch_compile and hasattr(torch, "compile"):
            try:
                self.model = torch.compile(self.model)
            except Exception:
                pass

        self.train_loader = train_loader or train_dataloader
        self.val_loader = val_loader or val_dataloader
        self.tokenizer = tokenizer

        # Logging infrastructure
        self.ckpt_dir = Path(self.config.checkpoint_dir)
        self.logger = TrainingRunLogger(
            run_id=self.run_id,
            output_dir=self.ckpt_dir,
            csv_path=self.ckpt_dir / "train_metrics.csv",
            jsonl_path=self.ckpt_dir / "train_logs.jsonl",
            tensorboard_dir=self.ckpt_dir / "tensorboard",
            metric_tag=self.config.metric_tag,
        )

        # Log complete run header metadata
        b_size = getattr(self.train_loader, "batch_size", 4)
        s_len = getattr(self.train_loader, "seq_len", getattr(getattr(self.train_loader, "dataset", None), "seq_len", 64))
        effective_tokens_per_step = (
            b_size * s_len * self.config.gradient_accumulation_steps
        )
        self.logger.log_header_metadata({
            "dataset_version": self.config.dataset_version,
            "tokenizer_version": self.config.tokenizer_version,
            "model_config": getattr(self.model, "config", {}).__dict__ if hasattr(getattr(self.model, "config", None), "__dict__") else {},
            "seed": self.config.seed,
            "optimizer": "AdamW",
            "learning_rate": self.config.learning_rate,
            "lr_schedule": "cosine",
            "warmup_steps": self.config.warmup_steps,
            "weight_decay": self.config.weight_decay,
            "batch_size": b_size,
            "gradient_accumulation_steps": self.config.gradient_accumulation_steps,
            "effective_tokens_per_step": effective_tokens_per_step,
            "precision": self.config.precision,
            "grad_clip": self.config.grad_clip,
            "save_checkpoint_steps": self.config.save_checkpoint_steps,
            "eval_interval_steps": self.config.eval_interval_steps,
            "device": str(self.device),
            "energy_or_cost": self.config.energy_or_cost,
        })

        self.optimizer = configure_adamw_optimizer(
            self.model,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        # Mixed precision setup
        self.amp_enabled = self.config.precision in ("fp16", "bf16") and self.device.type == "cuda"
        self.amp_dtype = torch.float16 if self.config.precision == "fp16" else torch.bfloat16
        self.scaler = torch.amp.GradScaler(device="cuda") if self.amp_enabled and self.config.precision == "fp16" else None

        # Tracking state
        self.current_step = 0
        self.total_tokens_processed = 0
        self.best_val_loss = float("inf")
        self.plateau_eval_count = 0
        self.lr_multiplier = 1.0

        torch.manual_seed(self.config.seed)

    def evaluate(
        self,
        max_eval_batches: Optional[int] = 10,
        full_eval: bool = False,
        data_loader: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Compute token-weighted cross-entropy loss and perplexity on held-out split.

        Args:
            max_eval_batches: Cap on batches evaluated (defaults to 10 for periodic eval).
            full_eval: If True, evaluates across the complete validation/test split (disables batch cap).
            data_loader: Optional loader override (e.g. to evaluate full test split).
        """
        loader = data_loader or self.val_loader
        if loader is None:
            return {"val_loss": 0.0, "val_perplexity": 0.0, "total_tokens": 0, "full_eval": full_eval}

        # Save and reset loader position so validation evaluation is always on the exact same held-out slice
        val_pos = loader.state_dict() if hasattr(loader, "state_dict") else None
        if hasattr(loader, "batch_idx"):
            loader.batch_idx = 0
            loader.epoch = 0
            loader._current_permutation = loader._get_epoch_permutation(0)

        self.model.eval()
        total_token_loss = 0.0
        total_tokens = 0
        batches = 0

        with torch.no_grad():
            for input_ids, targets in loader:
                input_ids = input_ids.to(self.device)
                targets = targets.to(self.device)

                with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
                    _, loss = self.model(input_ids, targets=targets)

                if loss is not None:
                    # Token count ignoring padding (-100) on shifted targets
                    valid_tokens = (targets[:, 1:] != -100).sum().item()
                    total_token_loss += loss.item() * valid_tokens
                    total_tokens += valid_tokens
                    batches += 1

                if not full_eval and max_eval_batches and batches >= max_eval_batches:
                    break
                if full_eval:
                    max_pass_batches = len(loader) if hasattr(loader, "__len__") else getattr(loader, "num_batches", None)
                    if max_pass_batches is not None and batches >= max_pass_batches:
                        break
                    if hasattr(loader, "epoch") and batches > 0 and getattr(loader, "batch_idx", -1) == 0:
                        break

        if val_pos and hasattr(loader, "load_state_dict"):
            loader.load_state_dict(val_pos)

        avg_loss = total_token_loss / max(1, total_tokens)
        perplexity = math.exp(min(avg_loss, 20.0))
        return {
            "val_loss": avg_loss,
            "val_perplexity": perplexity,
            "total_tokens_evaluated": total_tokens,
            "batches_evaluated": batches,
            "full_eval": full_eval,
        }

    def generate_probes(self) -> List[Dict[str, str]]:
        """Run greedy text generation on fixed ML probe prompts to evaluate linguistic quality."""
        if self.tokenizer is None or not self.config.probe_prompts:
            return []

        self.model.eval()
        results = []

        for prompt in self.config.probe_prompts:
            try:
                # Tokenize prompt using custom trained tokenizer
                enc = self.tokenizer.encode(prompt)
                input_ids = torch.tensor([enc.ids], dtype=torch.long, device=self.device)

                gen_ids = generate_tokens(
                    model=self.model,
                    input_ids=input_ids,
                    max_new_tokens=20,
                    temperature=0.0,
                    eos_token_id=getattr(self.tokenizer, "eos_id", 2),
                    use_cache=True,
                )

                # Decode continuation only
                new_tokens = gen_ids[0, input_ids.shape[1]:].tolist()
                continuation = self.tokenizer.decode(new_tokens)
                results.append({"prompt": prompt, "generated": continuation.strip()})
            except Exception as e:
                results.append({"prompt": prompt, "generated": f"[error: {e}]"})

        return results

    def resume_from_checkpoint(self, ckpt_path: Path) -> Dict[str, Any]:
        """Restore exact training state: model, optimizer, RNG, and dataloader position."""
        state = load_checkpoint(
            ckpt_path=ckpt_path,
            model=self.model,
            optimizer=self.optimizer,
            scaler=self.scaler,
            restore_rng=True,
        )
        self.current_step = state["step"]
        self.best_val_loss = state.get("val_loss", float("inf"))

        # Restore dataloader epoch and batch position
        data_pos = state.get("data_position", {})
        if data_pos and hasattr(self.train_loader, "load_state_dict"):
            self.train_loader.load_state_dict(data_pos)

        b_size = getattr(self.train_loader, "batch_size", 8)
        s_len = getattr(self.train_loader, "seq_len", 512)
        self.total_tokens_processed = state.get("total_tokens_processed", self.current_step * b_size * s_len)

        return state

    def train(self) -> List[Dict[str, Any]]:
        """Execute pretraining loop with gradient accumulation, clipping, and checkpointing."""
        self.model.train()
        history = []
        running_loss = 0.0
        accum_steps = self.config.gradient_accumulation_steps
        t_start = time.time()

        data_iter = iter(self.train_loader)

        while self.current_step < self.config.max_steps:
            input_ids, targets = next(data_iter)
            input_ids = input_ids.to(self.device)
            targets = targets.to(self.device)

            # Forward pass with mixed precision context
            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
                _, loss = self.model(input_ids, targets=targets)

            if loss is None:
                continue

            loss_scaled = loss / accum_steps

            if self.scaler is not None:
                self.scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            running_loss += loss.item()
            self.total_tokens_processed += input_ids.numel()

            # Gradient accumulation step boundary
            if (self.current_step + 1) % accum_steps == 0:
                # Gradient clipping with grad norm calculation
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)

                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.grad_clip
                ).item()

                # Calculate scheduled learning rate
                base_lr = get_cosine_lr(
                    self.current_step,
                    base_lr=self.config.learning_rate,
                    min_lr=self.config.min_learning_rate,
                    warmup_steps=self.config.warmup_steps,
                    max_steps=self.config.max_steps,
                )
                curr_lr = base_lr * self.lr_multiplier

                for pg in self.optimizer.param_groups:
                    pg["lr"] = curr_lr

                if self.scaler is not None:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()

                self.optimizer.zero_grad()

            self.current_step += 1
            elapsed = max(1e-5, time.time() - t_start)

            # Step logging
            epoch_num = getattr(self.train_loader, "epoch", 0)
            if self.current_step % self.config.log_interval_steps == 0 or self.current_step == self.config.max_steps:
                avg_step_loss = running_loss / self.config.log_interval_steps
                running_loss = 0.0
                tokens_per_sec = self.total_tokens_processed / elapsed
                memory_mb = torch.cuda.memory_allocated() / (1024 * 1024) if self.device.type == "cuda" else 0.0

                log_entry = {
                    "step": self.current_step,
                    "epoch": epoch_num,
                    "train_loss": avg_step_loss,
                    "learning_rate": curr_lr,
                    "grad_norm": grad_norm,
                    "tokens_per_sec": tokens_per_sec,
                    "total_tokens": self.total_tokens_processed,
                    "elapsed_seconds": elapsed,
                    "memory_mb": memory_mb,
                }
                history.append(log_entry)

                self.logger.log_step(
                    step=self.current_step,
                    epoch=epoch_num,
                    train_loss=avg_step_loss,
                    learning_rate=curr_lr,
                    grad_norm=grad_norm,
                    tokens_per_sec=tokens_per_sec,
                    total_tokens=self.total_tokens_processed,
                    elapsed_seconds=elapsed,
                    memory_mb=memory_mb,
                )

            # Periodic validation evaluation
            if self.current_step % self.config.eval_interval_steps == 0 or self.current_step == self.config.max_steps:
                val_eval = self.evaluate(max_eval_batches=5)
                val_loss = val_eval["val_loss"]

                self.logger.log_validation(
                    step=self.current_step,
                    epoch=epoch_num,
                    val_loss=val_loss,
                    val_perplexity=val_eval["val_perplexity"],
                    total_tokens=self.total_tokens_processed,
                    elapsed_seconds=elapsed,
                )

                # Check if best validation loss
                is_best = val_loss < (self.best_val_loss - self.config.min_delta)
                if is_best:
                    self.best_val_loss = val_loss
                    self.plateau_eval_count = 0
                else:
                    self.plateau_eval_count += 1

                # Plateau learning rate reduction
                if self.plateau_eval_count >= self.config.lr_reduce_patience:
                    self.lr_multiplier *= self.config.lr_reduce_factor

                # Save checkpoint with full RNG, optimizer, and dataloader state
                if self.current_step % self.config.save_checkpoint_steps == 0 or is_best or self.current_step == self.config.max_steps:
                    data_pos = self.train_loader.state_dict() if hasattr(self.train_loader, "state_dict") else {"step": self.current_step}
                    save_checkpoint(
                        model=self.model,
                        optimizer=self.optimizer,
                        step=self.current_step,
                        epoch=epoch_num,
                        val_loss=val_loss,
                        output_dir=self.ckpt_dir,
                        scaler=self.scaler,
                        data_position=data_pos,
                        is_best=is_best,
                        registry_file=self.ckpt_dir / "checkpoint_registry.json",
                    )

                    # Probe generations
                    probes = self.generate_probes()
                    if probes:
                        self.logger.log_probe_generations(self.current_step, probes)

                self.model.train()

                # Early stopping check
                if self.plateau_eval_count >= self.config.early_stopping_patience:
                    break

        self.logger.close()
        return history
