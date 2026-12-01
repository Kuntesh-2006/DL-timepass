"""Corrected 5-Epoch M3 Scratch Pretraining (3,155 optimizer updates / 12,620 micro-batches).

Tracks micro_batch_step and optimizer_step separately, computes cosine LR strictly
from optimizer_step, runs full 242-batch validation every 250 optimizer steps, and
saves complete recovery state in artifacts/checkpoints/m3_scratch_v2_5ep/.
"""

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import yaml
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.model.transformer import DecoderOnlyTransformer
from src.training.checkpoint import get_current_rng_states
from src.training.dataset import ResumableShardDataLoader
from src.training.trainer import configure_adamw_optimizer, get_cosine_lr


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def full_validate(model: torch.nn.Module, val_loader: ResumableShardDataLoader, device: torch.device, amp_enabled: bool) -> Dict[str, Any]:
    """Evaluate all 242 validation batches deterministically from batch 0 with token-weighted loss."""
    val_loader.batch_idx = 0
    val_loader.epoch = 0
    val_loader._current_permutation = val_loader._get_epoch_permutation(0)

    model.eval()
    total_loss = 0.0
    total_tokens = 0
    batches = 0
    max_batches = len(val_loader)

    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                _, loss = model(x, targets=y)
            if loss is not None:
                vt = (y[:, 1:] != -100).sum().item()
                total_loss += loss.item() * vt
                total_tokens += vt
                batches += 1
            if batches >= max_batches:
                break

    avg_loss = total_loss / max(1, total_tokens)
    ppl = math.exp(min(avg_loss, 20.0))
    model.train()
    return {
        "val_loss": avg_loss,
        "val_perplexity": ppl,
        "total_tokens_evaluated": total_tokens,
        "batches_evaluated": batches,
    }


def save_5ep_checkpoint(
    ckpt_dir: Path,
    file_name: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    micro_batch_step: int,
    optimizer_step: int,
    current_epoch: int,
    batch_idx: int,
    val_loss: float,
    val_ppl: float,
    lr: float,
    cfg: Dict[str, Any],
    dataset_hashes: Dict[str, str],
    tokenizer_hash: str,
    is_best: bool,
    registry: List[Dict[str, Any]],
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / file_name
    state = {
        "micro_batch_step": micro_batch_step,
        "optimizer_step": optimizer_step,
        "current_epoch": current_epoch,
        "batch_idx": batch_idx,
        "val_loss": val_loss,
        "val_perplexity": val_ppl,
        "learning_rate": lr,
        "model_config": model.config.__dict__,
        "training_config": cfg,
        "dataset_hashes": dataset_hashes,
        "tokenizer_sha256": tokenizer_hash,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "rng_states": get_current_rng_states(),
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    torch.save(state, ckpt_path)
    fhash = sha256_file(ckpt_path)

    shutil.copyfile(ckpt_path, ckpt_dir / "checkpoint_last.pt")
    if is_best:
        shutil.copyfile(ckpt_path, ckpt_dir / "checkpoint_best.pt")

    entry = {
        "file_name": file_name,
        "optimizer_step": optimizer_step,
        "micro_batch_step": micro_batch_step,
        "current_epoch": current_epoch,
        "batch_idx": batch_idx,
        "val_loss": round(val_loss, 6),
        "val_perplexity": round(val_ppl, 4),
        "is_best": is_best,
        "sha256": fhash,
        "saved_at": state["saved_at"],
    }
    registry.append(entry)
    (ckpt_dir / "checkpoint_registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    return ckpt_path


def run_preflight(cfg: Dict[str, Any]) -> Dict[str, Any]:
    print("=== MANDATORY 10-POINT PREFLIGHT CHECK ===")
    d_cfg, t_cfg = cfg["data"], cfg["training"]
    ckpt_dir = REPO_ROOT / cfg["checkpoints"]["dir"]

    # 1. Dataset files
    train_shard = REPO_ROOT / d_cfg["train_shard"]
    val_shard = REPO_ROOT / d_cfg["val_shard"]
    test_shard = REPO_ROOT / d_cfg["test_shard"]
    for p in (train_shard, val_shard, test_shard):
        assert p.exists(), f"Missing shard: {p}"
    tr_arr = np.memmap(train_shard, dtype=np.uint16, mode="r")
    va_arr = np.memmap(val_shard, dtype=np.uint16, mode="r")
    te_arr = np.memmap(test_shard, dtype=np.uint16, mode="r")
    assert len(tr_arr) == d_cfg["expected_train_tokens"]
    assert len(va_arr) == d_cfg["expected_val_tokens"]
    assert len(te_arr) == d_cfg["expected_test_tokens"]

    # 2. Tokenizer & vocab
    tok_path = REPO_ROOT / d_cfg["tokenizer_path"]
    assert tok_path.exists()
    tok = Tokenizer.from_file(str(tok_path))
    assert tok.get_vocab_size() == cfg["model"]["vocab_size"] == 16384
    assert int(tr_arr.max()) < 16384 and int(va_arr.max()) < 16384 and int(te_arr.max()) < 16384

    # 3-5. Model parameter count, fresh init, seed 42
    seed = cfg["seed"]
    assert seed == 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = DecoderOnlyTransformer.from_yaml(REPO_ROOT / cfg["model"]["config_path"])
    model.init_weights(seed=seed)
    params = model.count_parameters()
    assert params["total_parameters"] == 41951744

    # 6. Step accounting & dataloader check
    train_loader = ResumableShardDataLoader(train_shard, batch_size=t_cfg["micro_batch_size"], seq_len=t_cfg["seq_len"], seed=seed, shuffle=True)
    val_loader = ResumableShardDataLoader(val_shard, batch_size=t_cfg["micro_batch_size"], seq_len=t_cfg["seq_len"], seed=seed, shuffle=False)
    assert len(train_loader) == t_cfg["expected_micro_batches_per_epoch"] == 2524
    assert len(train_loader) * t_cfg["epochs"] == t_cfg["expected_total_micro_batches"] == 12620
    assert t_cfg["expected_total_micro_batches"] // t_cfg["gradient_accumulation_steps"] == t_cfg["expected_optimizer_steps"] == 3155
    assert len(val_loader) == 242

    # 8. Existing checkpoint protection
    assert str(ckpt_dir) != str(REPO_ROOT / "artifacts/checkpoints/m3_scratch_v2")
    for protected in ("checkpoint_m1_best.pt", "checkpoint_m2_best.pt", "checkpoint_m2_agent_best.pt"):
        assert (REPO_ROOT / "artifacts/checkpoints" / protected).exists()

    # 7 & 9. Mini dry-run (8 micro-batches = 2 optimizer steps + full validation)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    amp_enabled = (device.type == "cuda" and t_cfg["mixed_precision"] == "fp16")
    opt = configure_adamw_optimizer(model, lr=t_cfg["learning_rate"], weight_decay=t_cfg["weight_decay"])
    scaler = torch.amp.GradScaler(device="cuda") if amp_enabled else None

    init_val = full_validate(model, val_loader, device, amp_enabled)
    assert init_val["batches_evaluated"] == 242 and init_val["total_tokens_evaluated"] == 989296

    it = iter(train_loader)
    micro_step, opt_step = 0, 0
    for _ in range(8):
        x, y = next(it)
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            _, loss = model(x, targets=y)
        assert torch.isfinite(loss)
        loss_s = loss / t_cfg["gradient_accumulation_steps"]
        if scaler:
            scaler.scale(loss_s).backward()
        else:
            loss_s.backward()
        micro_step += 1
        if micro_step % t_cfg["gradient_accumulation_steps"] == 0:
            if scaler:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), t_cfg["grad_clip"])
            lr = get_cosine_lr(opt_step, t_cfg["learning_rate"], t_cfg["min_learning_rate"], t_cfg["warmup_optimizer_steps"], t_cfg["expected_optimizer_steps"])
            for pg in opt.param_groups:
                pg["lr"] = lr
            if scaler:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            opt.zero_grad()
            opt_step += 1

    assert micro_step == 8 and opt_step == 2
    lr_start = get_cosine_lr(0, t_cfg["learning_rate"], t_cfg["min_learning_rate"], t_cfg["warmup_optimizer_steps"], t_cfg["expected_optimizer_steps"])
    lr_mid = get_cosine_lr(1577, t_cfg["learning_rate"], t_cfg["min_learning_rate"], t_cfg["warmup_optimizer_steps"], t_cfg["expected_optimizer_steps"])
    lr_end = get_cosine_lr(3154, t_cfg["learning_rate"], t_cfg["min_learning_rate"], t_cfg["warmup_optimizer_steps"], t_cfg["expected_optimizer_steps"])

    summary = {
        "params": params["total_parameters"],
        "device": str(device),
        "init_val_loss": round(init_val["val_loss"], 4),
        "init_val_ppl": round(init_val["val_perplexity"], 2),
        "val_batches": init_val["batches_evaluated"],
        "val_tokens": init_val["total_tokens_evaluated"],
        "lr_step_0": round(lr_start, 8),
        "lr_step_1577": round(lr_mid, 8),
        "lr_step_3154": round(lr_end, 8),
        "preflight_status": "PASS",
    }
    print(json.dumps(summary, indent=2), flush=True)
    del model, opt, scaler, train_loader, val_loader
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def run_training(cfg: Dict[str, Any]) -> None:
    d_cfg, t_cfg = cfg["data"], cfg["training"]
    ckpt_dir = REPO_ROOT / cfg["checkpoints"]["dir"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = (device.type == "cuda" and t_cfg["mixed_precision"] == "fp16")

    train_shard = REPO_ROOT / d_cfg["train_shard"]
    val_shard = REPO_ROOT / d_cfg["val_shard"]
    tok_path = REPO_ROOT / d_cfg["tokenizer_path"]
    dataset_hashes = {"train": sha256_file(train_shard), "val": sha256_file(val_shard)}
    tok_hash = sha256_file(tok_path)

    model = DecoderOnlyTransformer.from_yaml(REPO_ROOT / cfg["model"]["config_path"]).to(device)
    model.init_weights(seed=seed)
    opt = configure_adamw_optimizer(model, lr=t_cfg["learning_rate"], weight_decay=t_cfg["weight_decay"])
    scaler = torch.amp.GradScaler(device="cuda") if amp_enabled else None

    train_loader = ResumableShardDataLoader(train_shard, batch_size=t_cfg["micro_batch_size"], seq_len=t_cfg["seq_len"], seed=seed, shuffle=True)
    val_loader = ResumableShardDataLoader(val_shard, batch_size=t_cfg["micro_batch_size"], seq_len=t_cfg["seq_len"], seed=seed, shuffle=False)

    registry: List[Dict[str, Any]] = []
    init_val = full_validate(model, val_loader, device, amp_enabled)
    print(f"Step 0 Full Val Loss: {init_val['val_loss']:.4f} | Val PPL: {init_val['val_perplexity']:.2f}", flush=True)
    save_5ep_checkpoint(ckpt_dir, "checkpoint_step_0.pt", model, opt, scaler, 0, 0, 0, 0, init_val["val_loss"], init_val["val_perplexity"], 0.0, cfg, dataset_hashes, tok_hash, False, registry)

    csv_path = ckpt_dir / "train_metrics.csv"
    csv_f = open(csv_path, "w", newline="", encoding="utf-8")
    writer = csv.writer(csv_f)
    writer.writerow(["timestamp", "epoch", "micro_batch_step", "optimizer_step", "train_loss", "val_loss", "val_perplexity", "lr", "grad_norm", "tokens_processed", "elapsed_sec", "peak_memory_mb"])

    best_val_loss = float("inf")
    micro_step = 0
    opt_step = 0
    tokens_processed = 0
    accum_steps = t_cfg["gradient_accumulation_steps"]
    total_opt_target = t_cfg["expected_optimizer_steps"]
    t0 = time.time()
    accum_loss = 0.0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    data_iter = iter(train_loader)
    model.train()

    while micro_step < t_cfg["expected_total_micro_batches"]:
        x, y = next(data_iter)
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            _, loss = model(x, targets=y)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss {loss.item()} at micro_step={micro_step}")

        loss_s = loss / accum_steps
        if scaler:
            scaler.scale(loss_s).backward()
        else:
            loss_s.backward()

        accum_loss += loss.item()
        micro_step += 1
        tokens_processed += x.numel()

        if micro_step % accum_steps == 0:
            if scaler:
                scaler.unscale_(opt)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), t_cfg["grad_clip"]).item()
            if not math.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite grad_norm at opt_step={opt_step}")

            curr_lr = get_cosine_lr(opt_step, t_cfg["learning_rate"], t_cfg["min_learning_rate"], t_cfg["warmup_optimizer_steps"], total_opt_target)
            for pg in opt.param_groups:
                pg["lr"] = curr_lr

            if scaler:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            opt.zero_grad()

            opt_step += 1
            step_loss = accum_loss / accum_steps
            accum_loss = 0.0
            elapsed = time.time() - t0
            peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0

            if opt_step % t_cfg["log_interval_opt_steps"] == 0 or opt_step == 1 or opt_step == total_opt_target:
                writer.writerow([datetime.now(timezone.utc).isoformat(), train_loader.epoch, micro_step, opt_step, round(step_loss, 6), "", "", curr_lr, round(grad_norm, 4), tokens_processed, round(elapsed, 2), round(peak_mb, 2)])
                csv_f.flush()
                if opt_step % 25 == 0 or opt_step == 1:
                    print(f"[Ep {train_loader.epoch} | Opt {opt_step}/{total_opt_target} | Micro {micro_step}] loss={step_loss:.4f} lr={curr_lr:.2e} gnorm={grad_norm:.3f} tok={tokens_processed:,} mem={peak_mb:.1f}MB", flush=True)

            if opt_step % t_cfg["eval_interval_opt_steps"] == 0 or opt_step == total_opt_target:
                val_res = full_validate(model, val_loader, device, amp_enabled)
                v_loss, v_ppl = val_res["val_loss"], val_res["val_perplexity"]
                is_best = v_loss < best_val_loss
                if is_best:
                    best_val_loss = v_loss
                writer.writerow([datetime.now(timezone.utc).isoformat(), train_loader.epoch, micro_step, opt_step, "", round(v_loss, 6), round(v_ppl, 4), curr_lr, "", tokens_processed, round(elapsed, 2), round(peak_mb, 2)])
                csv_f.flush()
                print(f"  >> [FULL VAL @ Opt {opt_step}] val_loss={v_loss:.4f} | val_ppl={v_ppl:.2f} | is_best={is_best}", flush=True)

                if is_best or opt_step % t_cfg["save_interval_opt_steps"] == 0 or opt_step == total_opt_target:
                    save_5ep_checkpoint(
                        ckpt_dir,
                        f"checkpoint_opt_{opt_step}.pt",
                        model, opt, scaler,
                        micro_step, opt_step, train_loader.epoch, train_loader.batch_idx,
                        v_loss, v_ppl, curr_lr, cfg, dataset_hashes, tok_hash, is_best, registry,
                    )

    csv_f.close()
    total_elapsed = time.time() - t0
    peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
    summary = {
        "micro_batch_steps": micro_step,
        "optimizer_steps": opt_step,
        "tokens_processed": tokens_processed,
        "elapsed_seconds": round(total_elapsed, 2),
        "peak_memory_mb": round(peak_mb, 2),
        "best_val_loss": round(best_val_loss, 6),
        "best_val_ppl": round(math.exp(min(best_val_loss, 20.0)), 4),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    (ckpt_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== TRAINING COMPLETE ===", json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/experiments/m3_scratch_v2_5ep.yaml")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load((REPO_ROOT / args.config).read_text(encoding="utf-8"))
    if args.preflight:
        run_preflight(cfg)
    else:
        run_preflight(cfg)
        run_training(cfg)


if __name__ == "__main__":
    main()
