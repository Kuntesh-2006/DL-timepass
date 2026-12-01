"""Phase 7B-R: M3 Agentic SFT with Controlled Conversational + Refusal Replay.

Implements:
  L_total = 0.85 * L_agent + 0.15 * L_conv_replay
where:
- L_agent uses `data/sft_agent_rebalanced/train.jsonl` (SFTChatDataset, assistant-only -100 masking)
- L_conv_replay uses `data/sft_rebalanced/train.jsonl` ONLY (SFTChatDataset, assistant-only -100 masking)
- Model selection uses `data/sft_agent/val.jsonl` strictly (never test.jsonl)
- Base checkpoint SHA-256 is verified strictly before loading
- Outputs are isolated under `artifacts/checkpoints/m3_sft_agent_rebalanced/`
"""

import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.utils.data import DataLoader

from src.training.dataset import ResumableShardDataLoader
from src.training.m3_sft import (
    build_model_from_config,
    compute_sha256,
    evaluate_forgetting_shard,
    evaluate_sft_validation,
    load_m3_base_checkpoint,
    save_sft_checkpoint,
)
from src.training.sft_dataset import SFTChatDataset
from src.training.trainer import configure_adamw_optimizer, get_cosine_lr


def run_m3_sft_agent_rebalanced(
    cfg: Dict[str, Any],
    repo_root: Path,
    device_override: Optional[str] = None,
) -> Dict[str, Any]:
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
    w_agent = float(t_cfg.get("agent_loss_weight", 0.85))
    w_replay = float(t_cfg.get("conversational_replay_weight", 0.15))

    tok_path = repo_root / d_cfg["tokenizer_path"]
    tok_sha = compute_sha256(tok_path)
    tokenizer = Tokenizer.from_file(str(tok_path))

    base_ckpt_path = repo_root / c_cfg["base_checkpoint"]
    expected_sha = c_cfg.get("expected_base_sha256")
    if expected_sha:
        actual_sha = compute_sha256(base_ckpt_path)
        if actual_sha.lower() != expected_sha.lower():
            raise ValueError(f"Base checkpoint SHA-256 mismatch: expected={expected_sha}, actual={actual_sha}")

    model = build_model_from_config(repo_root / cfg["model"]["config_path"])
    base_info = load_m3_base_checkpoint(base_ckpt_path, model, expected_tokenizer_sha256=tok_sha)
    model.to(device)

    max_seq_len = int(t_cfg["max_seq_len"])
    bs = int(t_cfg["micro_batch_size"])

    # Strictly train on train.jsonl and replay train.jsonl; validate on val.jsonl only (never test.jsonl)
    agent_train_ds = SFTChatDataset(str(repo_root / d_cfg["train_data"]), tokenizer, max_seq_len=max_seq_len)
    agent_val_ds = SFTChatDataset(str(repo_root / d_cfg["val_data"]), tokenizer, max_seq_len=max_seq_len)
    conv_replay_ds = SFTChatDataset(
        str(repo_root / d_cfg["conversational_replay_data"]), tokenizer, max_seq_len=max_seq_len
    )

    g_agent = torch.Generator().manual_seed(seed)
    g_replay = torch.Generator().manual_seed(seed + 1)
    train_loader = DataLoader(agent_train_ds, batch_size=bs, shuffle=True, generator=g_agent, drop_last=False)
    val_loader = DataLoader(agent_val_ds, batch_size=bs, shuffle=False, drop_last=False)
    replay_loader = DataLoader(conv_replay_ds, batch_size=bs, shuffle=True, generator=g_replay, drop_last=False)
    replay_iter = iter(replay_loader)

    val_shard_loader = ResumableShardDataLoader(
        repo_root / d_cfg["forgetting_val_shard"], batch_size=bs, seq_len=max_seq_len, seed=seed, shuffle=False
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
    forget_threshold = float(d_cfg.get("forgetting_loss_increase_threshold", 0.30))

    optimizer = configure_adamw_optimizer(model, weight_decay=weight_decay, lr=max_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    output_dir = repo_root / c_cfg["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline_forget = evaluate_forgetting_shard(
        model, val_shard_loader, device, amp_enabled=amp_enabled, threshold=forget_threshold
    )
    baseline_forget_loss = float(baseline_forget["shard_val_loss"])

    forgetting_log = output_dir / "forgetting_eval.jsonl"
    with open(forgetting_log, "w", encoding="utf-8") as ff:
        ff.write(json.dumps({"epoch": 0, "optimizer_step": 0, **baseline_forget}) + "\n")

    metrics_csv = output_dir / "sft_metrics.csv"
    micro_batch_step = 0
    optimizer_step = 0
    best_val_loss = float("inf")
    history: List[Dict[str, Any]] = []
    start_time = time.time()

    with open(metrics_csv, "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(
            cf,
            fieldnames=[
                "epoch",
                "micro_batch_step",
                "optimizer_step",
                "lr",
                "train_agent_loss",
                "train_replay_loss",
                "train_total_loss",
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
        writer.writeheader()

        for epoch in range(1, epochs + 1):
            model.train()
            ag_loss_sum, ag_toks = 0.0, 0
            rep_loss_sum, rep_toks = 0.0, 0
            num_batches = len(train_loader)
            optimizer.zero_grad(set_to_none=True)

            for batch_idx, batch in enumerate(train_loader):
                micro_batch_step += 1
                is_window_end = ((batch_idx + 1) % grad_accum == 0) or (batch_idx + 1 == num_batches)
                if (batch_idx % grad_accum) == 0:
                    window_len = min(grad_accum, num_batches - batch_idx)

                # 1. Agentic SFT batch (0.85 * L_agent)
                in_a = batch["input_ids"].to(device)
                lb_a = batch["labels"].to(device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                    _, loss_a = model(in_a, targets=lb_a)
                if loss_a is not None:
                    vt_a = int((lb_a[:, 1:] != -100).sum().item())
                    ag_loss_sum += float(loss_a.item()) * vt_a
                    ag_toks += vt_a
                    scaler.scale(loss_a * (w_agent / window_len)).backward()

                # 2. Conversational + refusal replay batch (0.15 * L_conv_replay)
                try:
                    rep_batch = next(replay_iter)
                except StopIteration:
                    replay_iter = iter(replay_loader)
                    rep_batch = next(replay_iter)
                in_r = rep_batch["input_ids"].to(device)
                lb_r = rep_batch["labels"].to(device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                    _, loss_r = model(in_r, targets=lb_r)
                if loss_r is not None:
                    vt_r = int((lb_r[:, 1:] != -100).sum().item())
                    rep_loss_sum += float(loss_r.item()) * vt_r
                    rep_toks += vt_r
                    scaler.scale(loss_r * (w_replay / window_len)).backward()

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

            avg_ag = ag_loss_sum / max(1, ag_toks)
            avg_rep = rep_loss_sum / max(1, rep_toks)
            avg_tot = w_agent * avg_ag + w_replay * avg_rep

            val_eval = evaluate_sft_validation(model, val_loader, device, amp_enabled=amp_enabled)
            forget_eval = evaluate_forgetting_shard(
                model,
                val_shard_loader,
                device,
                amp_enabled=amp_enabled,
                baseline_loss=baseline_forget_loss,
                threshold=forget_threshold,
            )

            with open(forgetting_log, "a", encoding="utf-8") as ff:
                ff.write(json.dumps({"epoch": epoch, "optimizer_step": optimizer_step, **forget_eval}) + "\n")

            improved = val_eval["val_loss"] < best_val_loss
            if improved:
                best_val_loss = val_eval["val_loss"]

            for fname in ([f"checkpoint_epoch_{epoch}.pt", "checkpoint_last.pt"] + (["checkpoint_best.pt"] if improved else [])):
                save_sft_checkpoint(
                    output_dir=output_dir,
                    filename=fname,
                    model=model,
                    optimizer=optimizer,
                    scaler=scaler,
                    epoch=epoch,
                    micro_batch_step=micro_batch_step,
                    optimizer_step=optimizer_step,
                    val_loss=val_eval["val_loss"],
                    val_ppl=val_eval["val_perplexity"],
                    best_val_loss=best_val_loss,
                    patience_counter=0,
                    forgetting_baseline_loss=baseline_forget_loss,
                    forgetting_metrics=forget_eval,
                    cfg=cfg,
                    tokenizer_sha256=tok_sha,
                )

            peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else 0.0
            row = {
                "epoch": epoch,
                "micro_batch_step": micro_batch_step,
                "optimizer_step": optimizer_step,
                "lr": round(lr, 8),
                "train_agent_loss": round(avg_ag, 6),
                "train_replay_loss": round(avg_rep, 6),
                "train_total_loss": round(avg_tot, 6),
                "val_loss": round(val_eval["val_loss"], 6),
                "val_perplexity": round(val_eval["val_perplexity"], 4),
                "shard_val_loss": round(forget_eval["shard_val_loss"], 6),
                "shard_val_perplexity": round(forget_eval["shard_val_perplexity"], 4),
                "shard_delta_vs_baseline": round(forget_eval["delta_vs_baseline"], 6),
                "forgetting_flagged": forget_eval["forgetting_flagged"],
                "peak_vram_mb": peak_vram_mb,
                "elapsed_sec": round(time.time() - start_time, 2),
            }
            print(
                f"[Epoch {epoch}/{epochs}] opt_step={optimizer_step} lr={lr:.2e} "
                f"L_ag={avg_ag:.4f} L_rep={avg_rep:.4f} L_tot={avg_tot:.4f} "
                f"val={val_eval['val_loss']:.4f} shard={forget_eval['shard_val_loss']:.4f} "
                f"({forget_eval['delta_vs_baseline']:+.4f}) vram={peak_vram_mb}MB",
                flush=True,
            )
            writer.writerow(row)
            cf.flush()
            history.append(row)

    return {
        "base_info": base_info,
        "baseline_forgetting": baseline_forget,
        "history": history,
        "best_val_loss": best_val_loss,
        "output_dir": str(output_dir),
    }
