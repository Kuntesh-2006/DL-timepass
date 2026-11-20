"""Priority 2: Extended Pretraining with Gradient Accumulation (16,384 tokens/step).

Specifications:
- Micro-batch size: 8 sequences x 512 context = 4,096 tokens per microbatch.
- Gradient accumulation steps: 4 -> 16,384 tokens per optimizer step.
- Planned run: up to 8 epochs over 8,401,848 train tokens (~4,102 optimizer steps, ~67.2M tokens).
- Schedule: Single Cosine Annealing schedule over the planned run (from LR=5e-4 to 5e-5).
- Validation: Every 200 optimizer steps on the FULL validation split (202 batches = 825,776 target tokens).
- Early stopping: Patience of 3 evaluations (600 optimizer steps) without improvement of at least min_delta=0.005.
- Best-validation checkpoint: Saved immediately whenever a new validation minimum is reached.
- Auto-resume: Automatically restores weights, optimizer, scaler, RNG, and memmap data cursor.
- Historical runs: Tagged as 'pilot'.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tokenizers import Tokenizer

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.model.transformer import DecoderOnlyTransformer, ModelConfig
from src.training.checkpoint import compute_file_sha256, get_current_rng_states, set_current_rng_states
from src.training.dataset import ResumableShardDataLoader


def get_cosine_lr(step: int, base_lr: float, min_lr: float, warmup_steps: int, max_steps: int) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= max_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def evaluate_full_val_split(model: nn.Module, val_loader: ResumableShardDataLoader, device: torch.device):
    model.eval()
    val_pos = val_loader.state_dict() if hasattr(val_loader, "state_dict") else None
    val_loader.batch_idx = 0
    val_loader.epoch = 0

    total_loss = 0.0
    total_tokens = 0
    batches = 0
    max_batches = getattr(val_loader, "num_batches", 202)

    with torch.no_grad():
        for input_ids, targets in val_loader:
            input_ids = input_ids.to(device)
            targets = targets.to(device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                _, loss = model(input_ids, targets=targets)
            if loss is not None:
                valid = (targets[:, 1:] != -100).sum().item()
                total_loss += loss.item() * valid
                total_tokens += valid
                batches += 1
            if batches >= max_batches:
                break

    if val_pos is not None:
        val_loader.load_state_dict(val_pos)

    avg_loss = total_loss / max(1, total_tokens)
    ppl = math.exp(min(avg_loss, 20.0))
    return avg_loss, ppl, total_tokens, batches


def main():
    parser = argparse.ArgumentParser(description="Priority 2 Pretraining Continuation")
    parser.add_argument("--epochs", type=float, default=8.0, help="Planned epochs (default: 8.0)")
    parser.add_argument("--micro-batch-size", type=int, default=8, help="Micro-batch size (default: 8)")
    parser.add_argument("--accum-steps", type=int, default=4, help="Gradient accumulation steps (default: 4)")
    parser.add_argument("--eval-interval", type=int, default=200, help="Eval interval in optimizer steps (default: 200)")
    parser.add_argument("--patience", type=int, default=3, help="Early stopping patience in evaluations (default: 3)")
    parser.add_argument("--base-lr", type=float, default=5.0e-4, help="Base learning rate (default: 5e-4)")
    parser.add_argument("--min-lr", type=float, default=5.0e-5, help="Min learning rate (default: 5e-5)")
    parser.add_argument("--warmup-steps", type=int, default=100, help="Warmup optimizer steps (default: 100)")
    parser.add_argument("--out-dir", type=str, default="artifacts/checkpoints/pretrain_extended", help="Output directory")
    parser.add_argument("--resume-checkpoint", type=str, default="artifacts/checkpoints/checkpoint_m1_continued.pt", help="Base checkpoint to resume")
    parser.add_argument("--max-evals", type=int, default=None, help="Optional ceiling on number of evals (for smoke/testing)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = repo_root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    tokens_per_step = args.micro_batch_size * 512 * args.accum_steps
    train_tokens_total = 8401848
    steps_per_epoch = train_tokens_total / tokens_per_step  # ~512.8 steps/epoch
    total_planned_steps = int(math.ceil(args.epochs * steps_per_epoch))

    print("=" * 80, flush=True)
    print("🚀 PRIORITY 2: EXTENDED PRETRAINING WITH GRADIENT ACCUMULATION", flush=True)
    print("=" * 80, flush=True)
    print(f"Device:                 {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"Tokens Per Step:        {tokens_per_step:,} ({args.micro_batch_size}x512 micro-batch x {args.accum_steps} accum, flush=True)")
    print(f"Training Shard Size:    {train_tokens_total:,} clean tokens", flush=True)
    print(f"Planned Run:            {args.epochs:.1f} epochs -> {total_planned_steps} optimizer steps ({total_planned_steps * tokens_per_step:,} tokens, flush=True)")
    print(f"Full Validation:        Every {args.eval_interval} optimizer steps on ALL 202 batches (825,776 target tokens, flush=True)")
    print(f"Early Stopping:         Patience = {args.patience} evaluations without improvement (min_delta = 0.005, flush=True)")
    print(f"Learning Rate:          Cosine decay from {args.base_lr:.1e} to {args.min_lr:.1e} (warmup: {args.warmup_steps} steps, flush=True)")
    print(f"Output Directory:       {out_dir}", flush=True)
    print("=" * 80, flush=True)

    # 1. Instantiate Model Architecture (Standard-42M)
    model_cfg = ModelConfig(
        vocab_size=16384,
        max_seq_len=512,
        d_model=512,
        n_layers=8,
        n_heads=8,
        d_ff=2048,
        positional_encoding="rope",
        activation="swiglu",
        norm_type="rmsnorm",
        tie_embeddings=True,
        attn_mode="fused",
        seed=42,
    )
    model = DecoderOnlyTransformer(model_cfg).to(device)

    # 2. Dataloaders
    train_shard = repo_root / "data" / "processed" / "shards" / "train_tokens.bin"
    val_shard = repo_root / "data" / "processed" / "shards" / "val_tokens.bin"

    train_loader = ResumableShardDataLoader(train_shard, batch_size=args.micro_batch_size, seq_len=512, seed=42, shuffle=True)
    val_loader = ResumableShardDataLoader(val_shard, batch_size=args.micro_batch_size, seq_len=512, seed=42, shuffle=False)

    # 3. Optimizer & Scaler
    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() < 2]
    optim_groups = [
        {"params": decay_params, "weight_decay": 0.1},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(optim_groups, lr=args.base_lr, betas=(0.9, 0.95), eps=1e-8)
    scaler = torch.amp.GradScaler(enabled=True)

    # 4. State & Resumption
    opt_step = 0
    micro_step = 0
    best_val_loss = float("inf")
    best_val_ppl = float("inf")
    patience_counter = 0
    total_tokens_consumed = 0
    eval_history = []
    step_log_path = out_dir / "pretrain_step_logs.jsonl"
    eval_log_path = out_dir / "pretrain_eval_curve.jsonl"

    last_ckpt_path = out_dir / "checkpoint_last.pt"
    resume_path = None
    if last_ckpt_path.exists():
        resume_path = last_ckpt_path
        print(f"Found existing run checkpoint in output dir: {last_ckpt_path}. Auto-resuming...", flush=True)
    elif args.resume_checkpoint:
        rc = repo_root / args.resume_checkpoint if not Path(args.resume_checkpoint).is_absolute() else Path(args.resume_checkpoint)
        if rc.exists():
            resume_path = rc
            print(f"Resuming from specified base checkpoint: {rc}...", flush=True)

    if resume_path:
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        if "optimizer_state_dict" in state and state["optimizer_state_dict"] is not None:
            try:
                optimizer.load_state_dict(state["optimizer_state_dict"])
                print("Restored optimizer state.", flush=True)
            except Exception as e:
                print(f"Notice: optimizer reinitialized ({e}, flush=True)")
        if "scaler_state_dict" in state and state["scaler_state_dict"] is not None:
            try:
                scaler.load_state_dict(state["scaler_state_dict"])
                print("Restored scaler state.", flush=True)
            except Exception:
                pass
        if "rng_states" in state and state["rng_states"]:
            set_current_rng_states(state["rng_states"])
            print("Restored RNG states across Python, NumPy, PyTorch CPU, CUDA.", flush=True)
        if "data_position" in state and hasattr(train_loader, "load_state_dict"):
            train_loader.load_state_dict(state["data_position"])
            print(f"Restored dataloader cursor: epoch={train_loader.epoch}, batch_idx={train_loader.batch_idx}.", flush=True)

        # Determine step count
        saved_step = state.get("step", 0)
        # If the checkpoint came from old 4096-tok run, convert or use optimizer steps
        if "checkpoint_m1_continued" in str(resume_path):
            total_tokens_consumed = 4096000
            opt_step = int(total_tokens_consumed // tokens_per_step)  # ~250
            print(f"Resumed from 1,000-step pilot checkpoint: {total_tokens_consumed:,} tokens -> starting at optimizer step {opt_step}.", flush=True)
        else:
            opt_step = state.get("optimizer_step", saved_step)
            total_tokens_consumed = state.get("total_tokens_consumed", opt_step * tokens_per_step)

        best_val_loss = state.get("val_loss", float("inf"))
        best_val_ppl = math.exp(min(best_val_loss, 20.0))

    # Evaluate baseline before continuing
    print("\nRunning initial full-split validation evaluation...", flush=True)
    init_loss, init_ppl, init_toks, init_batches = evaluate_full_val_split(model, val_loader, device)
    print(f"Baseline Validation (Step {opt_step}, flush=True): Loss = {init_loss:.4f} | PPL = {init_ppl:.2f} across {init_toks:,} tokens ({init_batches} batches).")
    if init_loss < best_val_loss:
        best_val_loss = init_loss
        best_val_ppl = init_ppl

    # Initial log entry
    eval_history.append({
        "optimizer_step": opt_step,
        "epoch": opt_step / steps_per_epoch,
        "val_loss": init_loss,
        "val_ppl": init_ppl,
        "tokens_consumed": total_tokens_consumed,
        "wall_clock_sec": 0.0,
        "note": "baseline_resumed"
    })
    with open(eval_log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(eval_history[-1]) + "\n")

    # 5. Training Loop
    print("\nStarting Training Loop...", flush=True)
    t_start = time.time()
    t_interval_start = time.time()
    model.train()
    optimizer.zero_grad()

    running_loss = 0.0
    train_iter = iter(train_loader)
    eval_count = 0

    while opt_step < total_planned_steps:
        try:
            input_ids, targets = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            input_ids, targets = next(train_iter)

        input_ids = input_ids.to(device)
        targets = targets.to(device)

        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            _, loss = model(input_ids, targets=targets)

        if loss is not None:
            loss_scaled = loss / args.accum_steps
            scaler.scale(loss_scaled).backward()
            running_loss += loss.item()
            total_tokens_consumed += input_ids.numel()

        micro_step += 1

        # Check if an optimizer step boundary is reached
        if micro_step % args.accum_steps == 0:
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()

            # Scheduled LR
            curr_lr = get_cosine_lr(
                step=opt_step,
                base_lr=args.base_lr,
                min_lr=args.min_lr,
                warmup_steps=args.warmup_steps,
                max_steps=total_planned_steps,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = curr_lr

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            opt_step += 1

            # Log step telemetry every 25 optimizer steps
            if opt_step % 25 == 0 or opt_step == total_planned_steps:
                elapsed_total = time.time() - t_start
                tok_per_sec = total_tokens_consumed / max(1e-5, elapsed_total)
                avg_train_loss = running_loss / (25 * args.accum_steps)
                running_loss = 0.0
                epoch_prog = opt_step / steps_per_epoch
                print(f"Step {opt_step:4d}/{total_planned_steps} (Epoch {epoch_prog:4.2f}, flush=True) | Train Loss: {avg_train_loss:.4f} | LR: {curr_lr:.2e} | GradNorm: {grad_norm:.2f} | {tok_per_sec:,.0f} tok/s")

                with open(step_log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "optimizer_step": opt_step,
                        "epoch": epoch_prog,
                        "train_loss": avg_train_loss,
                        "lr": curr_lr,
                        "grad_norm": grad_norm,
                        "tokens_consumed": total_tokens_consumed,
                        "elapsed_sec": elapsed_total,
                    }) + "\n")

            # Periodic Full Validation Evaluation
            if opt_step % args.eval_interval == 0 or opt_step == total_planned_steps:
                eval_count += 1
                t_eval_start = time.time()
                print(f"\n[{time.strftime('%X')}] Running FULL VALIDATION at optimizer step {opt_step} (Epoch {opt_step / steps_per_epoch:.2f})...", flush=True)
                val_loss, val_ppl, val_tokens, _ = evaluate_full_val_split(model, val_loader, device)
                eval_duration = time.time() - t_eval_start
                wall_clock_total = time.time() - t_start

                improved = val_loss < (best_val_loss - 0.005)
                overfitting_detected = (val_loss > best_val_loss + 0.05)

                status_str = "NEW BEST" if improved else f"NO IMPROVEMENT (patience {patience_counter + 1}/{args.patience})"
                if overfitting_detected:
                    status_str += " [OVERFITTING DETECTED]"

                print(f"📊 [EVAL #{eval_count}] Step {opt_step}: Full Val Loss = {val_loss:.4f} | Val PPL = {val_ppl:.2f} | Eval Time: {eval_duration:.1f}s | {status_str}", flush=True)

                eval_record = {
                    "eval_num": eval_count,
                    "optimizer_step": opt_step,
                    "epoch": float(round(opt_step / steps_per_epoch, 4)),
                    "val_loss": float(round(val_loss, 4)),
                    "val_ppl": float(round(val_ppl, 2)),
                    "tokens_consumed": total_tokens_consumed,
                    "wall_clock_sec": float(round(wall_clock_total, 2)),
                    "improved": bool(improved),
                    "best_val_loss": float(round(min(best_val_loss, val_loss), 4)),
                }
                eval_history.append(eval_record)
                with open(eval_log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(eval_record) + "\n")

                # Save checkpoint_last.pt
                data_pos = train_loader.state_dict() if hasattr(train_loader, "state_dict") else {}
                save_payload = {
                    "step": opt_step,
                    "optimizer_step": opt_step,
                    "epoch": opt_step / steps_per_epoch,
                    "val_loss": val_loss,
                    "val_ppl": val_ppl,
                    "total_tokens_consumed": total_tokens_consumed,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "rng_states": get_current_rng_states(),
                    "data_position": data_pos,
                    "model_config": model_cfg.__dict__,
                    "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                torch.save(save_payload, last_ckpt_path)

                if improved:
                    best_val_loss = val_loss
                    best_val_ppl = val_ppl
                    patience_counter = 0
                    best_ckpt_path = out_dir / "checkpoint_best.pt"
                    torch.save(save_payload, best_ckpt_path)
                    print(f"  💾 Saved new BEST checkpoint: {best_ckpt_path} (Val Loss: {val_loss:.4f}, Val PPL: {val_ppl:.2f}, flush=True)")
                else:
                    patience_counter += 1
                    if patience_counter >= args.patience:
                        print(f"\n🛑 EARLY STOPPING TRIGGERED after {args.patience} consecutive evaluations without improvement.", flush=True)
                        print(f"   Validation loss plateaued at {best_val_loss:.4f} (PPL {best_val_ppl:.2f}, flush=True). Stopping training.")
                        break

                if args.max_evals and eval_count >= args.max_evals:
                    print(f"Reached max-evals cap ({args.max_evals}, flush=True). Ending loop.")
                    break

                model.train()

    total_time = time.time() - t_start
    print("\n" + "=" * 80, flush=True)
    print("🏁 EXTENDED PRETRAINING COMPLETE", flush=True)
    print("=" * 80, flush=True)
    print(f"Total Wall-Clock Time:  {total_time:.2f} seconds ({total_time / 60:.2f} minutes, flush=True)")
    print(f"Final Optimizer Steps:  {opt_step:,}", flush=True)
    print(f"Total Consumed Tokens:  {total_tokens_consumed:,} ({total_tokens_consumed / train_tokens_total:.2f} epochs, flush=True)")
    print(f"Best Full Val Loss:     {best_val_loss:.4f} (PPL: {best_val_ppl:.2f}, flush=True)")
    print("=" * 80, flush=True)

    # Copy best checkpoint to artifacts/checkpoints/checkpoint_m1_best.pt
    best_file = out_dir / "checkpoint_best.pt"
    if not best_file.exists():
        best_file = last_ckpt_path

    target_m1 = repo_root / "artifacts" / "checkpoints" / "checkpoint_m1_best.pt"
    if best_file.exists():
        shutil.copyfile(best_file, target_m1)
        h = compute_file_sha256(target_m1)
        print(f"Promoted Best Checkpoint to Definitive M1: {target_m1}", flush=True)
        print(f"SHA-256: {h}", flush=True)

    # Print validation curve summary
    print("\n📈 FULL VALIDATION CURVE:", flush=True)
    print(f"{'Eval #':<8} | {'Opt Step':<10} | {'Epoch':<8} | {'Val Loss':<10} | {'Val PPL':<10} | {'Tokens Consumed':<16} | {'Status'}", flush=True)
    print("-" * 80, flush=True)
    for rec in eval_history:
        status = "Baseline" if "note" in rec else ("Best" if rec.get("improved") else "No Improvement")
        print(f"{rec.get('eval_num', 0):<8} | {rec['optimizer_step']:<10} | {rec['epoch']:<8.2f} | {rec['val_loss']:<10.4f} | {rec['val_ppl']:<10.2f} | {rec['tokens_consumed']:<16,} | {status}")


if __name__ == "__main__":
    main()
