"""Phase 7A-R: M3 Rebalanced SFT with Controlled Pretraining Replay.

Implements the exact mixed objective:
  L_total = 0.85 * L_SFT + 0.15 * L_replay
by accumulating scaled gradients from paired SFT (assistant-only -100 masked)
and replay (causal next-token prediction from combined_train_tokens.bin)
micro-batches within each gradient-accumulation window, while logging L_SFT,
L_replay, and L_total separately.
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


def run_m3_sft_rebalanced(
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
    w_sft = float(t_cfg.get("sft_loss_weight", 0.85))
    w_rep = float(t_cfg.get("replay_loss_weight", 0.15))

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

    train_dataset = SFTChatDataset(str(repo_root / d_cfg["train_data"]), tokenizer, max_seq_len=int(t_cfg["max_seq_len"]))
    val_dataset = SFTChatDataset(str(repo_root / d_cfg["val_data"]), tokenizer, max_seq_len=int(t_cfg["max_seq_len"]))
    val_no_ov_dataset = SFTChatDataset(
        str(repo_root / d_cfg["val_no_overlap_data"]), tokenizer, max_seq_len=int(t_cfg["max_seq_len"])
    )

    g = torch.Generator().manual_seed(seed)
    bs = int(t_cfg["micro_batch_size"])
    seq_len = int(t_cfg["max_seq_len"])
    train_loader = DataLoader(train_dataset, batch_size=bs, shuffle=True, generator=g, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=bs, shuffle=False, drop_last=False)
    val_no_ov_loader = DataLoader(val_no_ov_dataset, batch_size=bs, shuffle=False, drop_last=False)

    replay_loader = ResumableShardDataLoader(
        repo_root / d_cfg["replay_train_shard"], batch_size=bs, seq_len=seq_len, seed=seed, shuffle=True
    )
    replay_iter = iter(replay_loader)

    val_shard_loader = ResumableShardDataLoader(
        repo_root / d_cfg["forgetting_val_shard"], batch_size=bs, seq_len=seq_len, seed=seed, shuffle=False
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
                "train_sft_loss",
                "train_replay_loss",
                "train_total_loss",
                "val_loss",
                "val_perplexity",
                "val_no_overlap_loss",
                "val_no_overlap_ppl",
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
            sft_loss_sum, sft_toks = 0.0, 0
            rep_loss_sum, rep_toks = 0.0, 0
            num_batches = len(train_loader)
            optimizer.zero_grad(set_to_none=True)

            for batch_idx, batch in enumerate(train_loader):
                micro_batch_step += 1
                is_window_end = ((batch_idx + 1) % grad_accum == 0) or (batch_idx + 1 == num_batches)
                if (batch_idx % grad_accum) == 0:
                    window_len = min(grad_accum, num_batches - batch_idx)

                # 1. SFT forward + backward (0.85 * L_SFT)
                input_ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                    _, loss_sft = model(input_ids, targets=labels)
                if loss_sft is not None:
                    vt_sft = int((labels[:, 1:] != -100).sum().item())
                    sft_loss_sum += float(loss_sft.item()) * vt_sft
                    sft_toks += vt_sft
                    scaler.scale(loss_sft * (w_sft / window_len)).backward()

                # 2. Pretraining replay forward + backward (0.15 * L_replay)
                try:
                    rx, ry = next(replay_iter)
                except StopIteration:
                    replay_iter = iter(replay_loader)
                    rx, ry = next(replay_iter)
                rx, ry = rx.to(device), ry.to(device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                    _, loss_rep = model(rx, targets=ry)
                if loss_rep is not None:
                    vt_rep = int((ry[:, 1:] != -100).sum().item())
                    rep_loss_sum += float(loss_rep.item()) * vt_rep
                    rep_toks += vt_rep
                    scaler.scale(loss_rep * (w_rep / window_len)).backward()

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

            avg_sft = sft_loss_sum / max(1, sft_toks)
            avg_rep = rep_loss_sum / max(1, rep_toks)
            avg_tot = w_sft * avg_sft + w_rep * avg_rep

            sft_val = evaluate_sft_validation(model, val_loader, device, amp_enabled=amp_enabled)
            sft_val_no_ov = evaluate_sft_validation(model, val_no_ov_loader, device, amp_enabled=amp_enabled)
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

            improved = sft_val["val_loss"] < best_val_loss
            if improved:
                best_val_loss = sft_val["val_loss"]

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
                    val_loss=sft_val["val_loss"],
                    val_ppl=sft_val["val_perplexity"],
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
                "train_sft_loss": round(avg_sft, 6),
                "train_replay_loss": round(avg_rep, 6),
                "train_total_loss": round(avg_tot, 6),
                "val_loss": round(sft_val["val_loss"], 6),
                "val_perplexity": round(sft_val["val_perplexity"], 4),
                "val_no_overlap_loss": round(sft_val_no_ov["val_loss"], 6),
                "val_no_overlap_ppl": round(sft_val_no_ov["val_perplexity"], 4),
                "shard_val_loss": round(forget_eval["shard_val_loss"], 6),
                "shard_val_perplexity": round(forget_eval["shard_val_perplexity"], 4),
                "shard_delta_vs_baseline": round(forget_eval["delta_vs_baseline"], 6),
                "forgetting_flagged": forget_eval["forgetting_flagged"],
                "peak_vram_mb": peak_vram_mb,
                "elapsed_sec": round(time.time() - start_time, 2),
            }
            print(
                f"[Epoch {epoch}/{epochs}] opt_step={optimizer_step} lr={lr:.2e} "
                f"L_sft={avg_sft:.4f} L_rep={avg_rep:.4f} L_tot={avg_tot:.4f} "
                f"val={sft_val['val_loss']:.4f} val_no_ov={sft_val_no_ov['val_loss']:.4f} "
                f"shard={forget_eval['shard_val_loss']:.4f} ({forget_eval['delta_vs_baseline']:+.4f}) "
                f"vram={peak_vram_mb}MB",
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
