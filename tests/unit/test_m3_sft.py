"""Unit tests for Phase 7A: M3 Conversational SFT readiness."""

import json
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer

from src.model.transformer import DecoderOnlyTransformer, ModelConfig
from src.training.m3_sft import (
    build_model_from_config,
    compute_sha256,
    load_m3_base_checkpoint,
    run_m3_sft,
)
from src.training.sft_dataset import SFTChatDataset
from src.training.trainer import get_cosine_lr


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TOK_PATH = REPO_ROOT / "artifacts" / "tokenizer" / "bpe_16k" / "tokenizer.json"
M3_CKPT_PATH = REPO_ROOT / "artifacts" / "checkpoints" / "m3_scratch_v2_5ep" / "checkpoint_best.pt"
MODEL_CFG_PATH = REPO_ROOT / "configs" / "model.yaml"


def _make_tiny_model(vocab_size: int = 16384, max_seq_len: int = 128) -> DecoderOnlyTransformer:
    cfg = ModelConfig(
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        d_model=64,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        dropout=0.0,
        tie_embeddings=True,
    )
    model = DecoderOnlyTransformer(cfg)
    model.init_weights(seed=42)
    return model


def test_special_token_ids_match_bpe16k():
    tok = Tokenizer.from_file(str(TOK_PATH))
    assert tok.get_vocab_size() == 16384
    assert tok.token_to_id("<pad>") == 0
    assert tok.token_to_id("<bos>") == 1
    assert tok.token_to_id("<eos>") == 2
    assert tok.token_to_id("<unk>") == 3
    assert tok.token_to_id("<|system|>") == 4
    assert tok.token_to_id("<|user|>") == 5
    assert tok.token_to_id("<|assistant|>") == 6


def test_m3_checkpoint_loading_and_mismatch_guards(tmp_path: Path):
    if not M3_CKPT_PATH.exists():
        pytest.skip("M3 scratch checkpoint not present on disk")

    tok_sha = compute_sha256(TOK_PATH)
    model = build_model_from_config(MODEL_CFG_PATH)
    info = load_m3_base_checkpoint(M3_CKPT_PATH, model, expected_tokenizer_sha256=tok_sha)
    assert info["param_count"] == 41951744

    with pytest.raises(FileNotFoundError):
        load_m3_base_checkpoint(tmp_path / "missing.pt", model)

    with pytest.raises(ValueError, match="Tokenizer SHA-256 mismatch"):
        load_m3_base_checkpoint(M3_CKPT_PATH, model, expected_tokenizer_sha256="deadbeef")


def test_assistant_only_loss_masking(tmp_path: Path):
    tok = Tokenizer.from_file(str(TOK_PATH))
    jsonl = tmp_path / "sample.jsonl"
    rec = {
        "system": "You are an ML tutor.",
        "instruction": "What is bias-variance tradeoff?",
        "input": "",
        "response": "Bias is underfitting error and variance is sensitivity to noise.",
    }
    jsonl.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    ds = SFTChatDataset(str(jsonl), tok, max_seq_len=128)
    item = ds[0]
    input_ids = item["input_ids"]
    labels = item["labels"]

    asst_id = tok.token_to_id("<|assistant|>")
    asst_pos = (input_ids == asst_id).nonzero(as_tuple=True)[0].item()

    # Prompt tokens up to and including "<|assistant|>\n" must be masked (-100)
    assert torch.all(labels[: asst_pos + 2] == -100)

    # Response tokens must be unmasked and end with <eos>=2 before padding
    unmasked = labels[labels != -100]
    assert len(unmasked) > 0
    assert unmasked[-1].item() == 2

    # Padding tokens must be masked
    pad_positions = (input_ids == 0).nonzero(as_tuple=True)[0]
    if len(pad_positions) > 0:
        assert torch.all(labels[pad_positions] == -100)


def test_sft_dataset_truncation_preserves_delimiter_target_and_eos(tmp_path: Path):
    tok = Tokenizer.from_file(str(TOK_PATH))
    delim_ids = tok.encode("<eos>\n<|assistant|>\n").ids
    eos_id = tok.token_to_id("<eos>")

    jsonl = tmp_path / "trunc_cases.jsonl"
    long_user = " ".join(["gradient"] * 300)
    long_resp = " ".join(["backpropagation"] * 300)
    records = [
        # 0: Normal length
        {"system": "ML tutor.", "instruction": "Define SGD.", "input": "", "response": "Stochastic gradient descent."},
        # 1: Oversized prompt + normal response
        {"system": "ML tutor.", "instruction": long_user, "input": "", "response": "Short valid answer."},
        # 2: Normal prompt + oversized response
        {"system": "ML tutor.", "instruction": "Explain backprop.", "input": "", "response": long_resp},
        # 3: Both oversized
        {"system": "ML tutor.", "instruction": long_user, "input": "", "response": long_resp},
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    ds = SFTChatDataset(str(jsonl), tok, max_seq_len=128)
    for idx in range(len(ds)):
        item = ds[idx]
        inp = item["input_ids"].tolist()
        lbl = item["labels"].tolist()
        assert len(inp) == 128

        # Assistant delimiter <eos>\n<|assistant|>\n must be intact and fully masked
        delim_start = None
        for i in range(len(inp) - len(delim_ids) + 1):
            if inp[i : i + len(delim_ids)] == delim_ids:
                delim_start = i
                break
        assert delim_start is not None, f"Record {idx} lost assistant delimiter"
        assert all(x == -100 for x in lbl[: delim_start + len(delim_ids)])

        # At least 1 valid assistant target token and <eos> retained
        unmasked = [x for x in lbl[1:] if x != -100]
        assert len(unmasked) >= 1
        assert unmasked[-1] == eos_id


def test_cosine_lr_schedule_warmup_and_decay():
    # Warmup: 100 optimizer steps, base_lr=1e-4, min_lr=1e-5
    lr0 = get_cosine_lr(0, base_lr=1e-4, min_lr=1e-5, warmup_steps=100, max_steps=1437)
    lr50 = get_cosine_lr(50, base_lr=1e-4, min_lr=1e-5, warmup_steps=100, max_steps=1437)
    lr99 = get_cosine_lr(99, base_lr=1e-4, min_lr=1e-5, warmup_steps=100, max_steps=1437)
    lr_end = get_cosine_lr(1437, base_lr=1e-4, min_lr=1e-5, warmup_steps=100, max_steps=1437)

    assert lr0 < lr50 < lr99
    assert pytest.approx(lr99, rel=1e-4) == 1e-4
    assert pytest.approx(lr_end, rel=1e-4) == 1e-5


def _setup_synthetic_sft_env(tmp_path: Path) -> Dict[str, Any]:
    # Tiny model config + base checkpoint
    model_cfg = tmp_path / "model.yaml"
    model_cfg.write_text(
        "model:\n  vocab_size: 16384\n  max_seq_len: 128\n  d_model: 64\n  n_layers: 2\n  n_heads: 2\n  d_ff: 128\n  dropout: 0.0\n  tie_embeddings: true\n",
        encoding="utf-8",
    )
    model = _make_tiny_model()
    base_ckpt = tmp_path / "base" / "checkpoint_best.pt"
    base_ckpt.parent.mkdir(parents=True, exist_ok=True)
    tok_sha = compute_sha256(TOK_PATH)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_step": 100,
            "val_loss": 4.0,
            "tokenizer_sha256": tok_sha,
        },
        base_ckpt,
    )

    # Synthetic train (5 records -> with batch_size=2: 3 micro-batches/epoch, grad_accum=2 -> 2 opt_steps/epoch)
    train_jsonl = tmp_path / "train.jsonl"
    val_jsonl = tmp_path / "val.jsonl"
    lines = [
        json.dumps(
            {
                "system": "ML tutor.",
                "instruction": f"Explain concept {i}?",
                "input": "",
                "response": f"Concept {i} is a core machine learning idea.",
            }
        )
        for i in range(5)
    ]
    train_jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")
    val_jsonl.write_text("\n".join(lines[:2]) + "\n", encoding="utf-8")

    # Synthetic validation shard
    val_shard = tmp_path / "val_tokens.bin"
    arr = np.random.default_rng(42).integers(10, 1000, size=600, dtype=np.uint16)
    arr.tofile(val_shard)

    out_dir = tmp_path / "m3_sft_out"
    cfg = {
        "seed": 42,
        "device": "cpu",
        "model": {"config_path": str(model_cfg)},
        "data": {
            "tokenizer_path": str(TOK_PATH),
            "train_data": str(train_jsonl),
            "val_data": str(val_jsonl),
            "forgetting_val_shard": str(val_shard),
            "forgetting_loss_increase_threshold": 0.30,
        },
        "training": {
            "epochs": 1,
            "micro_batch_size": 2,
            "gradient_accumulation_steps": 2,
            "max_seq_len": 128,
            "learning_rate": 1e-4,
            "min_learning_rate": 1e-5,
            "warmup_optimizer_steps": 2,
            "weight_decay": 0.05,
            "grad_clip": 1.0,
            "early_stopping_patience": 3,
            "mixed_precision": "none",
        },
        "checkpoints": {
            "base_checkpoint": str(base_ckpt),
            "output_dir": str(out_dir),
        },
    }
    return {"cfg": cfg, "base_ckpt": base_ckpt, "out_dir": out_dir}


def test_grad_accum_checkpoint_isolation_and_resume(tmp_path: Path):
    env = _setup_synthetic_sft_env(tmp_path)
    cfg = env["cfg"]
    base_bytes_before = env["base_ckpt"].read_bytes()

    # Run 1 epoch: 5 samples, batch_size=2 -> 3 micro-batches, grad_accum=2 -> 2 optimizer_steps
    res1 = run_m3_sft(cfg, repo_root=Path("/"), device_override="cpu")
    assert len(res1["history"]) == 1
    assert res1["history"][0]["micro_batch_step"] == 3
    assert res1["history"][0]["optimizer_step"] == 2

    # Base checkpoint must remain untouched; outputs strictly inside out_dir
    assert env["base_ckpt"].read_bytes() == base_bytes_before
    out_dir = env["out_dir"]
    assert (out_dir / "checkpoint_last.pt").exists()
    assert (out_dir / "checkpoint_best.pt").exists()
    assert (out_dir / "checkpoint_epoch_1.pt").exists()
    assert (out_dir / "sft_metrics.csv").exists()
    assert (out_dir / "forgetting_eval.jsonl").exists()

    # Resume for epoch 2
    cfg["training"]["epochs"] = 2
    res2 = run_m3_sft(
        cfg,
        repo_root=Path("/"),
        resume_from=out_dir / "checkpoint_last.pt",
        device_override="cpu",
    )
    assert len(res2["history"]) == 1
    assert res2["history"][0]["epoch"] == 2
    assert res2["history"][0]["micro_batch_step"] == 6
    assert res2["history"][0]["optimizer_step"] == 4
