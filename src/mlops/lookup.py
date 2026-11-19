"""Model-version-to-data-version provenance lookup (Phase 12 / Rule 9).

Enables tracing any agent answer or prediction back to:
- Exact student checkpoint and SHA-256 hash
- Tokenizer version and SHA-256 hash
- Vector retrieval index version and SHA-256 hash
- Prompt version and template ID
- Ingested corpus release and manifest hash
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional


LOOKUP_JSON_PATH = Path("artifacts/mlops_lookup.json")

DEFAULT_PROVENANCE_MAPPING: Dict[str, Dict[str, Any]] = {
    "compact-domain-llm-35m": {
        "system_id": "M4",
        "description": "ReAct Agent Controller around M2 SFT student model with curriculum RAG and OutputVerifier",
        "checkpoint": {
            "file": "checkpoint_m2_best.pt",
            "path": "artifacts/checkpoints/sft/checkpoint_m2_best.pt",
            "sha256": "4e5362e4e4444315aa244a76f907c04468432de7d96a0d70b68f883195f80b95",
            "parameters": 41951744,
            "architecture": "pure_pytorch_decoder_only_transformer (8 layers, 512 hidden, 8 heads, RoPE, SwiGLU)",
        },
        "base_init_checkpoint": {
            "file": "checkpoint_step_0.pt",
            "path": "artifacts/checkpoints/checkpoint_step_0.pt",
            "sha256": "f037632e3b5e658ccf484304efa67a6dc77b7dfebb192f7f6814a5fc3d1b8f7d",
            "seed": 42,
            "rule_2_guarantee": "Zero pretrained weights. Random init seed 42.",
        },
        "tokenizer": {
            "version": "bpe_16k",
            "vocab_size": 16384,
            "path": "artifacts/tokenizer/bpe_16k/tokenizer.json",
            "sha256": "6a96892f12d9deb4fc12748ac2b7beea11eccc5a3373b48da07a82287ae2d80d",
            "trained_on": "data/processed/train.jsonl exclusively (no test leakage)",
        },
        "retrieval_index": {
            "version": "faiss_minilm_v1",
            "index_path": "artifacts/vector_index/default/index.faiss",
            "sha256": "eba159feb2ce28ab7b1e4b197731f072863faf88462881e0fb568055e174b58b",
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2 (declared external component, frozen)",
            "dimension": 384,
            "chunk_sizes": [256, 512, 1024],
        },
        "prompt": {
            "version": "react-agent-v1.0",
            "max_token_budget": 350,
            "protocol": "ReAct ActionProtocol (JSON repair and validate layer, 5-step cap)",
        },
        "training_data": {
            "corpus_release": "v5.2-corpus-freeze",
            "total_documents": 5810,
            "clean_pretraining_tokens": 10125684,
            "train_tokens": 8396929,
            "val_tokens": 829888,
            "test_tokens": 898867,
            "sources": [
                "WikiText-103 Subsample (SRC-GEN-001)",
                "Wikipedia ML Category Articles (SRC-DOM-002)",
                "Scikit-Learn User Guide (SRC-DOM-003)",
                "arXiv cs.LG & stat.ML Abstracts (SRC-DOM-004)",
                "Wikibooks ML/Math Modules (SRC-DOM-005)",
                "Wikipedia Additional Categories (SRC-DOM-006)",
                "PyTorch & NumPy Documentation (SRC-COD-001)",
                "Scikit-Learn Examples (SRC-COD-002)",
                "Python Tutorials & Library Docs (SRC-COD-003)",
                "NumPy User Guide (SRC-COD-004)",
            ],
            "manifest_file": "data/eval/manifest_sha256.json",
            "manifest_sha256": "1993f7f133cb8504c5f830a8ed30488f991fffee8c12e9cf60fbb9483c7235ab",
        },
    },
    "scratch-transformer-m2-v1": {
        "system_id": "M2",
        "description": "Supervised fine-tuned student model with instruction conditioning",
        "checkpoint": {
            "file": "checkpoint_m2_best.pt",
            "path": "artifacts/checkpoints/sft/checkpoint_m2_best.pt",
            "sha256": "4e5362e4e4444315aa244a76f907c04468432de7d96a0d70b68f883195f80b95",
        },
        "tokenizer": {
            "version": "bpe_16k",
            "path": "artifacts/tokenizer/bpe_16k/tokenizer.json",
            "sha256": "6a96892f12d9deb4fc12748ac2b7beea11eccc5a3373b48da07a82287ae2d80d",
        },
        "prompt": {
            "version": "sft-instruction-v1.0",
            "template": "<|im_start|>system\\n{system}<|im_end|>\\n<|im_start|>user\\n{instruction}<|im_end|>\\n<|im_start|>assistant\\n",
        },
    },
    "scratch-transformer-m1-v1": {
        "system_id": "M1",
        "description": "Pretrained base student model (random init seed 42)",
        "checkpoint": {
            "file": "checkpoint_step_0.pt",
            "path": "artifacts/checkpoints/checkpoint_step_0.pt",
            "sha256": "f037632e3b5e658ccf484304efa67a6dc77b7dfebb192f7f6814a5fc3d1b8f7d",
        },
        "tokenizer": {
            "version": "bpe_16k",
            "path": "artifacts/tokenizer/bpe_16k/tokenizer.json",
            "sha256": "6a96892f12d9deb4fc12748ac2b7beea11eccc5a3373b48da07a82287ae2d80d",
        },
    },
}


class ProvenanceLookup:
    """Provides traceable lookup mapping between model execution and underlying data artifacts."""

    def __init__(self, lookup_path: Path = LOOKUP_JSON_PATH):
        self.lookup_path = Path(lookup_path)
        self.mapping = self._load()

    def _load(self) -> Dict[str, Any]:
        if self.lookup_path.exists():
            try:
                with open(self.lookup_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return DEFAULT_PROVENANCE_MAPPING

    def get_provenance(self, model_version: str = "compact-domain-llm-35m") -> Optional[Dict[str, Any]]:
        """Retrieve full lineage and artifact hashes for a model version."""
        return self.mapping.get(model_version, self.mapping.get("compact-domain-llm-35m"))

    def trace_answer(self, answer_metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Enrich answer metadata with exact cryptographic artifact provenance."""
        model_ver = answer_metadata.get("model_version", "compact-domain-llm-35m")
        prov = self.get_provenance(model_ver) or {}
        return {
            "answer_meta": answer_metadata,
            "provenance": prov,
        }

    def save_lookup(self) -> None:
        """Persist lookup graph to disk."""
        self.lookup_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.lookup_path, "w", encoding="utf-8") as f:
            json.dump(self.mapping, f, indent=2)


if __name__ == "__main__":
    lookup = ProvenanceLookup()
    lookup.save_lookup()
    print(f"MLOps lookup saved to {LOOKUP_JSON_PATH}")
