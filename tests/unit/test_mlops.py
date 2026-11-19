"""Unit tests for MLOps checkpoint registry and provenance lookup (Phase 12 / Rule 9)."""

from pathlib import Path
import pytest

from src.mlops.registry import CheckpointRegistry
from src.mlops.lookup import ProvenanceLookup


def test_checkpoint_registry_loading():
    """Verify registry loads recorded checkpoints and metadata."""
    registry = CheckpointRegistry()
    ckpts = registry.list_checkpoints()
    assert len(ckpts) >= 2
    assert "checkpoint_step_0.pt" in ckpts
    assert "checkpoint_m2_best.pt" in ckpts


def test_checkpoint_integrity_verification():
    """Verify on-disk checkpoints match recorded cryptographic SHA-256 hashes."""
    registry = CheckpointRegistry()
    results = registry.verify_all_checkpoints()
    assert results["checkpoint_step_0.pt"] is True
    assert results["checkpoint_m2_best.pt"] is True


def test_provenance_lookup():
    """Verify lookup resolves full lineage for M4 student agent."""
    lookup = ProvenanceLookup()
    meta = lookup.get_provenance("compact-domain-llm-35m")
    assert meta is not None
    assert meta["system_id"] == "M4"
    assert "4e5362e4e4444315aa244a76f907c04468432de7d96a0d70b68f883195f80b95" in meta["checkpoint"]["sha256"]
    assert "6a96892f12d9deb4fc12748ac2b7beea11eccc5a3373b48da07a82287ae2d80d" in meta["tokenizer"]["sha256"]
    assert "v5.2-corpus-freeze" in meta["training_data"]["corpus_release"]
