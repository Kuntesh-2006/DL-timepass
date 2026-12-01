"""Unit tests for Phase 7B-R: Agentic + Conversational Replay Trainer."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.model.transformer import DecoderOnlyTransformer, ModelConfig
from src.training.m3_sft import compute_sha256
from src.training.m3_sft_agent_rebalanced import run_m3_sft_agent_rebalanced


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TOK_PATH = REPO_ROOT / "artifacts" / "tokenizer" / "bpe_16k" / "tokenizer.json"


def _make_tiny_ckpt(tmp_path: Path) -> Path:
    cfg = ModelConfig(
        vocab_size=16384, max_seq_len=128, d_model=64, n_layers=2, n_heads=2, d_ff=128, dropout=0.0, tie_embeddings=True
    )
    model = DecoderOnlyTransformer(cfg)
    model.init_weights(seed=42)
    ckpt = tmp_path / "base" / "checkpoint_best.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state_dict": model.state_dict(), "tokenizer_sha256": compute_sha256(TOK_PATH)},
        ckpt,
    )
    return ckpt


def test_agent_replay_trainer_sha_guard_and_step_accounting(tmp_path: Path):
    model_cfg = tmp_path / "model.yaml"
    model_cfg.write_text(
        "model:\n  vocab_size: 16384\n  max_seq_len: 128\n  d_model: 64\n  n_layers: 2\n  n_heads: 2\n  d_ff: 128\n  dropout: 0.0\n  tie_embeddings: true\n",
        encoding="utf-8",
    )
    base_ckpt = _make_tiny_ckpt(tmp_path)
    base_sha = compute_sha256(base_ckpt)

    ag_train = tmp_path / "ag_train.jsonl"
    ag_val = tmp_path / "ag_val.jsonl"
    conv_replay = tmp_path / "conv_replay.jsonl"

    ag_rows = [
        json.dumps({"system": "ML tutor.", "instruction": f"Calc {i}", "input": "", "response": f'{{"action":"final_answer","arguments":{{"answer":"{i}"}}}}'})
        for i in range(5)
    ]
    ag_train.write_text("\n".join(ag_rows) + "\n", encoding="utf-8")
    ag_val.write_text("\n".join(ag_rows[:2]) + "\n", encoding="utf-8")
    conv_replay.write_text("\n".join(ag_rows[:3]) + "\n", encoding="utf-8")

    val_shard = tmp_path / "val_tokens.bin"
    np.random.default_rng(42).integers(10, 1000, size=600, dtype=np.uint16).tofile(val_shard)

    out_dir = tmp_path / "out_7br"
    cfg = {
        "seed": 42,
        "device": "cpu",
        "model": {"config_path": str(model_cfg)},
        "data": {
            "tokenizer_path": str(TOK_PATH),
            "train_data": str(ag_train),
            "val_data": str(ag_val),
            "conversational_replay_data": str(conv_replay),
            "forgetting_val_shard": str(val_shard),
            "forgetting_loss_increase_threshold": 0.30,
        },
        "training": {
            "epochs": 1,
            "micro_batch_size": 2,
            "gradient_accumulation_steps": 2,
            "max_seq_len": 128,
            "agent_loss_weight": 0.85,
            "conversational_replay_weight": 0.15,
            "learning_rate": 2e-5,
            "min_learning_rate": 5e-6,
            "warmup_optimizer_steps": 1,
            "weight_decay": 0.05,
            "grad_clip": 1.0,
            "mixed_precision": "none",
        },
        "checkpoints": {
            "base_checkpoint": str(base_ckpt),
            "expected_base_sha256": "deadbeef",
            "output_dir": str(out_dir),
        },
    }

    with pytest.raises(ValueError, match="Base checkpoint SHA-256 mismatch"):
        run_m3_sft_agent_rebalanced(cfg, repo_root=Path("/"), device_override="cpu")

    cfg["checkpoints"]["expected_base_sha256"] = base_sha
    res = run_m3_sft_agent_rebalanced(cfg, repo_root=Path("/"), device_override="cpu")
    assert len(res["history"]) == 1
    assert res["history"][0]["micro_batch_step"] == 3
    assert res["history"][0]["optimizer_step"] == 2
    assert (out_dir / "checkpoint_best.pt").exists()
    assert (out_dir / "sft_metrics.csv").exists()
