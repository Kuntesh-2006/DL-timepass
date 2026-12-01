"""Phase 7A: M3 Conversational Supervised Fine-Tuning (SFT) Implementation.

Fine-tunes the 5-epoch scratch-pretrained M3 checkpoint on clean conversational
instruction data (`data/sft_clean/`) with:
- Assistant-only loss masking (`ignore_index=-100`)
- Separate micro-batch and optimizer-step accounting
- Gradient accumulation with exact scaling on partial final windows
- Optimizer-step cosine learning rate schedule with linear warmup
- Pre-training and per-epoch catastrophic-forgetting evaluation on the complete
  combined validation token shard (`combined_val_tokens.bin`)
- Checkpoint isolation strictly inside `artifacts/checkpoints/m3_sft/`
- Epoch-level resume support
"""

import csv
import hashlib
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import yaml
from tokenizers import Tokenizer
from torch.utils.data import DataLoader

from src.model.transformer import DecoderOnlyTransformer, ModelConfig
from src.training.checkpoint import get_current_rng_states, set_current_rng_states
from src.training.dataset import ResumableShardDataLoader
from src.training.sft_dataset import SFTChatDataset
from src.training.trainer import configure_adamw_optimizer, get_cosine_lr


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def build_model_from_config(model_cfg_path: Path) -> DecoderOnlyTransformer:
    """Instantiate the compact 41.95M DecoderOnlyTransformer from YAML config."""
    with open(model_cfg_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    m_conf = raw.get("model", raw)
    config = ModelConfig(
        vocab_size=m_conf.get("vocab_size", 16384),
        max_seq_len=m_conf.get("max_seq_len", 512),
        d_model=m_conf.get("d_model", 512),
        n_layers=m_conf.get("n_layers", 8),
        n_heads=m_conf.get("n_heads", 8),
        d_ff=m_conf.get("d_ff", 2048),
        dropout=m_conf.get("dropout", 0.1),
        tie_embeddings=m_conf.get("tie_embeddings", m_conf.get("tie_word_embeddings", True)),
    )
    return DecoderOnlyTransformer(config)


def load_m3_base_checkpoint(
    ckpt_path: Path,
    model: DecoderOnlyTransformer,
    expected_tokenizer_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Load M3 scratch weights strictly without falling back to random init or M2."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"M3 base checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model_state_dict")
    if state_dict is None:
        raise KeyError(f"Checkpoint {ckpt_path} does not contain 'model_state_dict'")

    if expected_tokenizer_sha256 is not None:
        ckpt_tok_sha = ckpt.get("tokenizer_sha256")
        if ckpt_tok_sha and ckpt_tok_sha != expected_tokenizer_sha256:
            raise ValueError(
                f"Tokenizer SHA-256 mismatch: checkpoint={ckpt_tok_sha}, disk={expected_tokenizer_sha256}"
            )

    model.load_state_dict(state_dict, strict=True)
    return {
        "base_checkpoint": str(ckpt_path),
        "base_optimizer_step": ckpt.get("optimizer_step"),
        "base_val_loss": ckpt.get("val_loss"),
        "param_count": sum(p.numel() for p in model.parameters()),
    }


def evaluate_sft_validation(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    amp_enabled: bool = False,
) -> Dict[str, Any]:
    """Compute token-weighted assistant-only validation loss and perplexity."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    batches = 0

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                _, loss = model(input_ids, targets=labels)
            if loss is not None:
                valid_tokens = int((labels[:, 1:] != -100).sum().item())
                if valid_tokens > 0:
                    total_loss += float(loss.item()) * valid_tokens
                    total_tokens += valid_tokens
                    batches += 1

    avg_loss = total_loss / max(1, total_tokens)
    ppl = math.exp(min(avg_loss, 20.0))
    if was_training:
        model.train()
    return {
        "val_loss": avg_loss,
        "val_perplexity": ppl,
        "evaluated_tokens": total_tokens,
        "batches_evaluated": batches,
    }


def evaluate_forgetting_shard(
    model: torch.nn.Module,
    val_shard_loader: ResumableShardDataLoader,
    device: torch.device,
    amp_enabled: bool = False,
    baseline_loss: Optional[float] = None,
    threshold: float = 0.30,
) -> Dict[str, Any]:
    """Evaluate the complete validation token shard deterministically from batch 0."""
    val_shard_loader.batch_idx = 0
    val_shard_loader.epoch = 0
    val_shard_loader._current_permutation = val_shard_loader._get_epoch_permutation(0)

    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    batches = 0
    max_batches = len(val_shard_loader)

    with torch.no_grad():
        for x, y in val_shard_loader:
            x, y = x.to(device), y.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                _, loss = model(x, targets=y)
            if loss is not None:
                valid_tokens = int((y[:, 1:] != -100).sum().item())
                total_loss += float(loss.item()) * valid_tokens
                total_tokens += valid_tokens
                batches += 1
            if batches >= max_batches:
                break

    avg_loss = total_loss / max(1, total_tokens)
    ppl = math.exp(min(avg_loss, 20.0))
    delta = (avg_loss - baseline_loss) if baseline_loss is not None else 0.0
    flagged = bool(baseline_loss is not None and delta > threshold)

    if was_training:
        model.train()
    return {
        "shard_val_loss": avg_loss,
        "shard_val_perplexity": ppl,
        "evaluated_tokens": total_tokens,
        "batches_evaluated": batches,
        "delta_vs_baseline": delta,
        "forgetting_flagged": flagged,
        "threshold": threshold,
    }


def save_sft_checkpoint(
    output_dir: Path,
    filename: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    epoch: int,
    micro_batch_step: int,
    optimizer_step: int,
    val_loss: float,
    val_ppl: float,
    best_val_loss: float,
    patience_counter: int,
    forgetting_baseline_loss: float,
    forgetting_metrics: Dict[str, Any],
    cfg: Dict[str, Any],
    tokenizer_sha256: str,
) -> Path:
    """Save SFT checkpoint exclusively inside output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / filename
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "rng_states": get_current_rng_states(),
        "epoch": epoch,
        "micro_batch_step": micro_batch_step,
        "optimizer_step": optimizer_step,
        "val_loss": val_loss,
        "val_perplexity": val_ppl,
        "best_val_loss": best_val_loss,
        "patience_counter": patience_counter,
        "forgetting_baseline_loss": forgetting_baseline_loss,
        "forgetting_metrics": forgetting_metrics,
        "model_config": model.config.__dict__,
        "training_config": cfg,
        "tokenizer_sha256": tokenizer_sha256,
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    torch.save(payload, ckpt_path)
    return ckpt_path


def run_m3_sft(
    cfg: Dict[str, Any],
    repo_root: Path,
    resume_from: Optional[Path] = None,
    device_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute Stage 7A M3 Conversational SFT from config."""
    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device_str = device_override or cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)
    t_cfg = cfg["training"]
    d_cfg = cfg["data"]
    c_cfg = cfg["checkpoints"]

    amp_enabled = (device.type == "cuda") and (t_cfg.get("mixed_precision", "fp16") == "fp16")

    tok_path = repo_root / d_cfg["tokenizer_path"]
    tok_sha = compute_sha256(tok_path)
    tokenizer = Tokenizer.from_file(str(tok_path))

    model = build_model_from_config(repo_root / cfg["model"]["config_path"])
    base_info = load_m3_base_checkpoint(
        repo_root / c_cfg["base_checkpoint"],
        model,
        expected_tokenizer_sha256=tok_sha,
    )
    model.to(device)

    train_dataset = SFTChatDataset(
        str(repo_root / d_cfg["train_data"]),
        tokenizer,
        max_seq_len=int(t_cfg["max_seq_len"]),
    )
    val_dataset = SFTChatDataset(
        str(repo_root / d_cfg["val_data"]),
        tokenizer,
        max_seq_len=int(t_cfg["max_seq_len"]),
    )

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(t_cfg["micro_batch_size"]),
        shuffle=True,
        generator=g,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(t_cfg["micro_batch_size"]),
        shuffle=False,
        drop_last=False,
    )

    shard_loader = ResumableShardDataLoader(
        repo_root / d_cfg["forgetting_val_shard"],
        batch_size=int(t_cfg["micro_batch_size"]),
        seq_len=int(t_cfg["max_seq_len"]),
        seed=seed,
        shuffle=False,
    )

    epochs = int(t_cfg["epochs"])
    grad_accum = int(t_cfg["gradient_accumulation_steps"])
    opt_steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_opt_steps = epochs * opt_steps_per_epoch

    max_lr = float(t_cfg["learning_rate"])
    min_lr = float(t_cfg["min_learning_rate"])
    warmup_steps = int(t_cfg["warmup_optimizer_steps"])
    weight_decay = float(t_cfg["weight_decay"])
    grad_clip = float(t_cfg["grad_clip"])
    patience = int(t_cfg.get("early_stopping_patience", 3))
    forget_threshold = float(d_cfg.get("forgetting_loss_increase_threshold", 0.30))

    optimizer = configure_adamw_optimizer(model, weight_decay=weight_decay, lr=max_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    output_dir = repo_root / c_cfg["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    start_epoch = 1
    micro_batch_step = 0
    optimizer_step = 0
    best_val_loss = float("inf")
    patience_counter = 0
    baseline_forget: Optional[Dict[str, Any]] = None

    if resume_from is not None and resume_from.exists():
        ckpt = torch.load(resume_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        if ckpt.get("rng_states") is not None:
            set_current_rng_states(ckpt["rng_states"])
        start_epoch = int(ckpt["epoch"]) + 1
        micro_batch_step = int(ckpt["micro_batch_step"])
        optimizer_step = int(ckpt["optimizer_step"])
        best_val_loss = float(ckpt["best_val_loss"])
        patience_counter = int(ckpt["patience_counter"])
        baseline_forget = {"shard_val_loss": float(ckpt["forgetting_baseline_loss"])}
    else:
        baseline_forget = evaluate_forgetting_shard(
            model, shard_loader, device, amp_enabled=amp_enabled, threshold=forget_threshold
        )

    baseline_forget_loss = float(baseline_forget["shard_val_loss"])

    metrics_csv = output_dir / "sft_metrics.csv"
    write_header = not (resume_from is not None and metrics_csv.exists())
    csv_mode = "a" if not write_header else "w"
    forgetting_log = output_dir / "forgetting_eval.jsonl"
    flog_mode = "a" if (resume_from is not None and forgetting_log.exists()) else "w"

    if flog_mode == "w":
        with open(forgetting_log, "w", encoding="utf-8") as ff:
            ff.write(json.dumps({"epoch": 0, "optimizer_step": 0, **baseline_forget}) + "\n")

    history: List[Dict[str, Any]] = []
    start_time = time.time()

    with open(metrics_csv, csv_mode, newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(
            cf,
            fieldnames=[
                "epoch",
                "micro_batch_step",
                "optimizer_step",
                "lr",
                "train_loss",
                "val_loss",
                "val_perplexity",
                "shard_val_loss",
                "shard_val_perplexity",
                "shard_delta_vs_baseline",
                "forgetting_flagged",
                "peak_vram_mb",
                "elapsed_sec",
            ],
        )
        if write_header:
            writer.writeheader()

        for epoch in range(start_epoch, epochs + 1):
            model.train()
            epoch_train_loss = 0.0
            epoch_valid_tokens = 0
            num_batches = len(train_loader)
            optimizer.zero_grad(set_to_none=True)

            for batch_idx, batch in enumerate(train_loader):
                micro_batch_step += 1
                input_ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)

                is_window_end = ((batch_idx + 1) % grad_accum == 0) or (batch_idx + 1 == num_batches)
                if (batch_idx % grad_accum) == 0:
                    remaining = num_batches - batch_idx
                    window_len = min(grad_accum, remaining)

                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                    _, loss = model(input_ids, targets=labels)

                if loss is not None:
                    valid_tokens = int((labels[:, 1:] != -100).sum().item())
                    epoch_train_loss += float(loss.item()) * valid_tokens
                    epoch_valid_tokens += valid_tokens
                    scaled_loss = loss / window_len
                    scaler.scale(scaled_loss).backward()

                if is_window_end:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    lr = get_cosine_lr(
                        optimizer_step,
                        base_lr=max_lr,
                        min_lr=min_lr,
                        warmup_steps=warmup_steps,
                        max_steps=total_opt_steps,
                    )
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    optimizer_step += 1

            avg_train_loss = epoch_train_loss / max(1, epoch_valid_tokens)
            sft_val = evaluate_sft_validation(model, val_loader, device, amp_enabled=amp_enabled)
            forget_eval = evaluate_forgetting_shard(
                model,
                shard_loader,
                device,
                amp_enabled=amp_enabled,
                baseline_loss=baseline_forget_loss,
                threshold=forget_threshold,
            )

            with open(forgetting_log, "a", encoding="utf-8") as ff:
                ff.write(
                    json.dumps({"epoch": epoch, "optimizer_step": optimizer_step, **forget_eval}) + "\n"
                )

            improved = sft_val["val_loss"] < best_val_loss
            if improved:
                best_val_loss = sft_val["val_loss"]
                patience_counter = 0
            else:
                patience_counter += 1

            save_sft_checkpoint(
                output_dir=output_dir,
                filename=f"checkpoint_epoch_{epoch}.pt",
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch,
                micro_batch_step=micro_batch_step,
                optimizer_step=optimizer_step,
                val_loss=sft_val["val_loss"],
                val_ppl=sft_val["val_perplexity"],
                best_val_loss=best_val_loss,
                patience_counter=patience_counter,
                forgetting_baseline_loss=baseline_forget_loss,
                forgetting_metrics=forget_eval,
                cfg=cfg,
                tokenizer_sha256=tok_sha,
            )
            save_sft_checkpoint(
                output_dir=output_dir,
                filename="checkpoint_last.pt",
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch,
                micro_batch_step=micro_batch_step,
                optimizer_step=optimizer_step,
                val_loss=sft_val["val_loss"],
                val_ppl=sft_val["val_perplexity"],
                best_val_loss=best_val_loss,
                patience_counter=patience_counter,
                forgetting_baseline_loss=baseline_forget_loss,
                forgetting_metrics=forget_eval,
                cfg=cfg,
                tokenizer_sha256=tok_sha,
            )
            if improved:
                save_sft_checkpoint(
                    output_dir=output_dir,
                    filename="checkpoint_best.pt",
                    model=model,
                    optimizer=optimizer,
                    scaler=scaler,
                    epoch=epoch,
                    micro_batch_step=micro_batch_step,
                    optimizer_step=optimizer_step,
                    val_loss=sft_val["val_loss"],
                    val_ppl=sft_val["val_perplexity"],
                    best_val_loss=best_val_loss,
                    patience_counter=patience_counter,
                    forgetting_baseline_loss=baseline_forget_loss,
                    forgetting_metrics=forget_eval,
                    cfg=cfg,
                    tokenizer_sha256=tok_sha,
                )

            peak_vram_mb = (
                round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
                if device.type == "cuda"
                else 0.0
            )
            row = {
                "epoch": epoch,
                "micro_batch_step": micro_batch_step,
                "optimizer_step": optimizer_step,
                "lr": round(lr, 8),
                "train_loss": round(avg_train_loss, 6),
                "val_loss": round(sft_val["val_loss"], 6),
                "val_perplexity": round(sft_val["val_perplexity"], 4),
                "shard_val_loss": round(forget_eval["shard_val_loss"], 6),
                "shard_val_perplexity": round(forget_eval["shard_val_perplexity"], 4),
                "shard_delta_vs_baseline": round(forget_eval["delta_vs_baseline"], 6),
                "forgetting_flagged": forget_eval["forgetting_flagged"],
                "peak_vram_mb": peak_vram_mb,
                "elapsed_sec": round(time.time() - start_time, 2),
            }
            print(f"[Epoch {epoch}/{epochs}] opt_step={optimizer_step} lr={lr:.2e} train_loss={avg_train_loss:.4f} val_loss={sft_val['val_loss']:.4f} val_ppl={sft_val['val_perplexity']:.2f} shard_loss={forget_eval['shard_val_loss']:.4f} delta={forget_eval['delta_vs_baseline']:+.4f} peak_vram_mb={peak_vram_mb}", flush=True)
            writer.writerow(row)
            cf.flush()
            history.append(row)

            if patience_counter >= patience:
                break

    return {
        "base_info": base_info,
        "baseline_forgetting": baseline_forget,
        "history": history,
        "best_val_loss": best_val_loss,
        "output_dir": str(output_dir),
    }
