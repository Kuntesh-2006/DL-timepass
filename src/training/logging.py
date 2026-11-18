"""Audit-compliant training run logger tracking all execution metadata and metrics (Rules 2 & 5)."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional, Union
import torch

MetricTag = str  # "pilot", "smoke", "synthetic", "final", "unrun"


def get_git_commit_hash() -> str:
    """Retrieve current git commit hash, or 'uncommitted' if unavailable."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
        return commit
    except Exception:
        return "git_unavailable"


class TrainingRunLogger:
    """Logs full training metadata, step metrics, validation results, and probe generations."""

    def __init__(
        self,
        run_id: str,
        output_dir: Union[str, Path],
        csv_path: Optional[Union[str, Path]] = None,
        jsonl_path: Optional[Union[str, Path]] = None,
        tensorboard_dir: Optional[Union[str, Path]] = None,
        metric_tag: str = "pilot",
    ):
        self.run_id = run_id
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metric_tag = metric_tag

        self.jsonl_path = Path(jsonl_path) if jsonl_path else (self.output_dir / "train_logs.jsonl")
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)

        self.csv_path = Path(csv_path) if csv_path else (self.output_dir / "train_metrics.csv")
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)

        self.tb_dir = Path(tensorboard_dir) if tensorboard_dir else (self.output_dir / "tensorboard")
        self.tb_writer = None
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.tb_dir.mkdir(parents=True, exist_ok=True)
            self.tb_writer = SummaryWriter(log_dir=str(self.tb_dir))
        except Exception as e:
            self.tb_writer = None
            # Honest logging notice per Rule 5
            print(f"  • [Logger Notice] TensorBoard is not installed ({e.__class__.__name__}). Proceeding with primary JSONL and CSV logging.")

        self.csv_initialized = self.csv_path.exists() and self.csv_path.stat().st_size > 0
        self.csv_headers = [
            "timestamp",
            "run_id",
            "step",
            "epoch",
            "train_loss",
            "val_loss",
            "val_perplexity",
            "learning_rate",
            "grad_norm",
            "tokens_per_sec",
            "total_tokens",
            "elapsed_seconds",
            "memory_mb",
            "tag",
        ]

    def log_header_metadata(self, config_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Record the complete training run specification and environment parameters."""
        metadata = {
            "run_id": self.run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "git_commit": get_git_commit_hash(),
            "dataset_version": config_dict.get("dataset_version", "v1.2-ingested"),
            "tokenizer_version": config_dict.get("tokenizer_version", "bpe_16k"),
            "model_config": config_dict.get("model_config", {}),
            "random_seed": config_dict.get("seed", 42),
            "optimizer": config_dict.get("optimizer", "AdamW"),
            "learning_rate": config_dict.get("learning_rate", 6.0e-4),
            "scheduler": config_dict.get("lr_schedule", "cosine"),
            "warmup_steps": config_dict.get("warmup_steps", 1000),
            "weight_decay": config_dict.get("weight_decay", 0.1),
            "batch_size": config_dict.get("batch_size", 32),
            "gradient_accumulation": config_dict.get("gradient_accumulation_steps", 4),
            "effective_tokens_per_step": config_dict.get("effective_tokens_per_step", 32 * 4 * 512),
            "precision": config_dict.get("precision", "fp32"),
            "gradient_clip": config_dict.get("grad_clip", 1.0),
            "checkpoint_interval": config_dict.get("save_checkpoint_steps", 1000),
            "validation_interval": config_dict.get("eval_interval_steps", 500),
            "total_tokens": 0,
            "device": config_dict.get("device", "cpu"),
            "elapsed_time": 0.0,
            "energy_or_cost": config_dict.get("energy_or_cost", "0.0 kWh (unmeasured/pilot)"),
            "tag": self.metric_tag,
        }

        # Write metadata JSON
        meta_file = self.output_dir / "run_metadata.json"
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        # Log initial event
        self._write_jsonl({"event": "run_start", "metadata": metadata})
        return metadata

    def log_step(
        self,
        step: int,
        epoch: int,
        train_loss: float,
        learning_rate: float,
        grad_norm: float,
        tokens_per_sec: float,
        total_tokens: int,
        elapsed_seconds: float,
        memory_mb: float = 0.0,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Log a periodic training step to JSONL, CSV, and TensorBoard."""
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "step": step,
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": "",
            "val_perplexity": "",
            "learning_rate": learning_rate,
            "grad_norm": round(grad_norm, 4),
            "tokens_per_sec": round(tokens_per_sec, 2),
            "total_tokens": total_tokens,
            "elapsed_seconds": round(elapsed_seconds, 2),
            "memory_mb": round(memory_mb, 2),
            "tag": self.metric_tag,
        }
        if extra:
            entry.update(extra)

        self._write_jsonl(entry)
        self._write_csv(entry)

        if self.tb_writer:
            self.tb_writer.add_scalar("train/loss", train_loss, step)
            self.tb_writer.add_scalar("train/learning_rate", learning_rate, step)
            self.tb_writer.add_scalar("train/grad_norm", grad_norm, step)
            self.tb_writer.add_scalar("train/tokens_per_sec", tokens_per_sec, step)

    def log_validation(
        self,
        step: int,
        epoch: int,
        val_loss: float,
        val_perplexity: float,
        total_tokens: int,
        elapsed_seconds: float,
    ) -> None:
        """Log validation evaluation metrics."""
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "step": step,
            "epoch": epoch,
            "train_loss": "",
            "val_loss": round(val_loss, 6),
            "val_perplexity": round(val_perplexity, 4),
            "learning_rate": "",
            "grad_norm": "",
            "tokens_per_sec": "",
            "total_tokens": total_tokens,
            "elapsed_seconds": round(elapsed_seconds, 2),
            "memory_mb": "",
            "tag": self.metric_tag,
        }
        self._write_jsonl(entry)
        self._write_csv(entry)

        if self.tb_writer:
            self.tb_writer.add_scalar("val/loss", val_loss, step)
            self.tb_writer.add_scalar("val/perplexity", val_perplexity, step)

    def log_probe_generations(
        self,
        step: int,
        generations: List[Dict[str, str]],
    ) -> None:
        """Log fixed domain probe prompt generations at checkpoint milestones."""
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "step": step,
            "event": "probe_generations",
            "probes": generations,
            "tag": self.metric_tag,
        }
        self._write_jsonl(entry)

        if self.tb_writer:
            text_md = "  \n".join([f"**Prompt:** {g['prompt']}  \n**Generated:** {g['generated']}" for g in generations])
            self.tb_writer.add_text("probes", text_md, step)

    def _write_jsonl(self, entry: Dict[str, Any]) -> None:
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def _write_csv(self, entry: Dict[str, Any]) -> None:
        write_header = not self.csv_initialized
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.csv_headers, extrasaction="ignore")
            if write_header:
                writer.writeheader()
                self.csv_initialized = True
            writer.writerow(entry)

    def close(self) -> None:
        """Flush and close all logging buffers."""
        if self.tb_writer:
            try:
                self.tb_writer.flush()
                self.tb_writer.close()
            except Exception:
                pass


# Backward compatible MetricLogger alias
class MetricLogger:
    def __init__(self, log_path: Union[str, Path]):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, metric_name: str, value: Any, tag: str, notes: str = "", step: int = 0) -> Dict[str, Any]:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "step": step,
            "metric": metric_name,
            "value": value,
            "tag": tag,
            "notes": notes,
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return entry
