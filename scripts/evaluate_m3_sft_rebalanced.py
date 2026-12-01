"""Evaluate Phase 7A-R (m3_sft_rebalanced/checkpoint_best.pt) on 500 frozen_eval questions + val shard."""

import json
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate_m3_base_vs_sft import (
    generate_for_model,
    load_frozen_500,
    summarize_outputs,
)
from src.training.dataset import ResumableShardDataLoader
from src.training.m3_sft import (
    build_model_from_config,
    compute_sha256,
    evaluate_forgetting_shard,
    load_m3_base_checkpoint,
)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok_path = REPO_ROOT / "artifacts" / "tokenizer" / "bpe_16k" / "tokenizer.json"
    tok_sha = compute_sha256(tok_path)
    tokenizer = Tokenizer.from_file(str(tok_path))

    ckpt_r = REPO_ROOT / "artifacts" / "checkpoints" / "m3_sft_rebalanced" / "checkpoint_best.pt"
    hash_r = compute_sha256(ckpt_r)
    print(f"M3 SFT Rebalanced SHA-256: {hash_r}", flush=True)

    items = load_frozen_500()
    shard_path = REPO_ROOT / "data" / "processed_v2" / "shards" / "combined_val_tokens.bin"
    shard_loader = ResumableShardDataLoader(shard_path, batch_size=8, seq_len=512, seed=42, shuffle=False)

    model = build_model_from_config(REPO_ROOT / "configs" / "model.yaml")
    load_m3_base_checkpoint(ckpt_r, model, expected_tokenizer_sha256=tok_sha)
    model.to(device)

    shard_eval = evaluate_forgetting_shard(
        model, shard_loader, device, amp_enabled=(device.type == "cuda"), baseline_loss=3.6375534332488195
    )
    out_500 = generate_for_model(model, tokenizer, items, device, raw_mode=False, max_new_tokens=96)
    glc_items = [it for it in items if it["group"] == "general_language_completion"]
    raw_glc = generate_for_model(model, tokenizer, glc_items, device, raw_mode=True, max_new_tokens=64)

    pred_dir = REPO_ROOT / "artifacts" / "eval_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    out_path = pred_dir / "m3_sft_rebalanced_500.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for r in out_500:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "checkpoint_hash": hash_r,
        "shard_eval": shard_eval,
        "frozen_500": summarize_outputs(out_500),
        "raw_glc_50": summarize_outputs(raw_glc),
        "predictions_file": str(out_path),
    }
    (pred_dir / "m3_sft_rebalanced_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
