"""Checkpoint registry management with SHA-256 verification and auditability (Phase 12 / Rule 9)."""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_REGISTRY_PATH = Path("artifacts/checkpoints/registry.json")


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hash of a file on disk."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


class CheckpointRegistry:
    """Manages model checkpoint records, cryptographic validation, and metadata tracing."""

    def __init__(self, registry_path: Path = DEFAULT_REGISTRY_PATH):
        self.registry_path = Path(registry_path)
        self.data: Dict[str, Any] = self._load()

    def _load(self) -> Dict[str, Any]:
        """Load registry from JSON file."""
        if not self.registry_path.exists():
            return {"checkpoint_registry_version": "v1.0", "checkpoints": {}}
        with open(self.registry_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def list_checkpoints(self) -> List[str]:
        """List registered checkpoint filenames."""
        return list(self.data.get("checkpoints", {}).keys())

    def get_checkpoint_meta(self, checkpoint_name: str) -> Optional[Dict[str, Any]]:
        """Retrieve recorded metadata for a checkpoint."""
        return self.data.get("checkpoints", {}).get(checkpoint_name)

    def verify_checkpoint_integrity(self, checkpoint_name: str) -> bool:
        """Verify that on-disk checkpoint matches recorded SHA-256 hash."""
        meta = self.get_checkpoint_meta(checkpoint_name)
        if not meta:
            return False
        file_path = Path(meta["path"])
        if not file_path.exists():
            return False
        actual_hash = compute_sha256(file_path)
        return actual_hash.lower() == meta["sha256"].lower()

    def verify_all_checkpoints(self) -> Dict[str, bool]:
        """Verify all registered checkpoints on disk."""
        return {ckpt: self.verify_checkpoint_integrity(ckpt) for ckpt in self.list_checkpoints()}
