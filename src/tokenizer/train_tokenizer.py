"""Custom Byte-Pair Encoding (BPE) tokenizer training toolkit (Rules 1, 7 & 9).

Rule 1: Never use a pretrained LLM tokenizer as the only tokenizer.
Rule 7: Tokenizer is trained on the train split only.
Rule 9: Fixed seeds, config-driven runs, deterministic training.
"""

import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional
import yaml

# Ensure project root is on sys.path
REPO_ROOT = Path(__file__).parent.parent.parent.resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from src.data.ingest import compute_file_sha256, make_immutable

DEFAULT_SPECIAL_TOKENS = [
    "<pad>",           # Index 0
    "<bos>",           # Index 1
    "<eos>",           # Index 2
    "<unk>",           # Index 3
    "<|system|>",      # Index 4
    "<|user|>",        # Index 5
    "<|assistant|>",   # Index 6
    "<|tool|>",        # Index 7
    "<|observation|>", # Index 8
    "<|end_tool|>",    # Index 9
]


def load_train_split_texts(train_jsonl_path: Path) -> List[str]:
    """Load pretraining texts strictly from the train split (Rule 7)."""
    train_jsonl_path = Path(train_jsonl_path)
    if not train_jsonl_path.exists():
        raise FileNotFoundError(f"Training split file not found: {train_jsonl_path}")

    texts: List[str] = []
    with open(train_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                t = item.get("text", "")
                if t.strip():
                    texts.append(t)
    return texts


def train_custom_bpe_tokenizer(
    training_texts: List[str],
    vocab_size: int = 16384,
    special_tokens: Optional[List[str]] = None,
    min_frequency: int = 2,
    unk_token: str = "<unk>",
) -> Tokenizer:
    """Train a custom byte-level BPE tokenizer on provided text iterator.

    Uses ByteLevel pre-tokenizer and ByteLevelDecoder to guarantee that any arbitrary byte
    sequence is representable, ensuring unknown token rate is exactly 0.0%.
    """
    if special_tokens is None:
        special_tokens = list(DEFAULT_SPECIAL_TOKENS)

    # 1. Initialize BPE model
    tokenizer = Tokenizer(BPE(unk_token=unk_token))

    # 2. Byte-level pre-tokenization and byte-level decoding
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()

    # 3. Configure BpeTrainer with ByteLevel alphabet
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=False,
    )

    # 4. Train from iterator
    tokenizer.train_from_iterator(training_texts, trainer=trainer)

    # 5. Assert strict special token ID preservation across configurations
    for expected_id, token_str in enumerate(special_tokens):
        actual_id = tokenizer.token_to_id(token_str)
        assert actual_id == expected_id, (
            f"Special token ID mismatch for '{token_str}': expected {expected_id}, got {actual_id}."
        )

    return tokenizer


def save_tokenizer_artifacts(
    tokenizer: Tokenizer,
    version_id: str,
    output_dir: Path,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save full tokenizer files, merges, normalization config, and version manifest."""
    output_dir = Path(output_dir) / version_id
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save standard Hugging Face tokenizer.json
    tok_json_path = output_dir / "tokenizer.json"
    tokenizer.save(str(tok_json_path))

    # 2. Save vocab.json (deterministic key sorting)
    vocab = tokenizer.get_vocab()
    vocab_path = output_dir / "vocab.json"
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2, sort_keys=True, ensure_ascii=False)

    # 3. Save special tokens map
    specials_map = {
        "pad_token": {"token": "<pad>", "id": tokenizer.token_to_id("<pad>")},
        "bos_token": {"token": "<bos>", "id": tokenizer.token_to_id("<bos>")},
        "eos_token": {"token": "<eos>", "id": tokenizer.token_to_id("<eos>")},
        "unk_token": {"token": "<unk>", "id": tokenizer.token_to_id("<unk>")},
        "additional_special_tokens": [
            {"token": "<|system|>", "id": tokenizer.token_to_id("<|system|>")},
            {"token": "<|user|>", "id": tokenizer.token_to_id("<|user|>")},
            {"token": "<|assistant|>", "id": tokenizer.token_to_id("<|assistant|>")},
            {"token": "<|tool|>", "id": tokenizer.token_to_id("<|tool|>")},
            {"token": "<|observation|>", "id": tokenizer.token_to_id("<|observation|>")},
            {"token": "<|end_tool|>", "id": tokenizer.token_to_id("<|end_tool|>")},
        ],
    }
    with open(output_dir / "special_tokens_map.json", "w", encoding="utf-8") as f:
        json.dump(specials_map, f, indent=2)

    # 4. Save config metadata
    config_record = {
        "version_id": version_id,
        "algorithm": "Byte-Level BPE",
        "vocab_size": tokenizer.get_vocab_size(),
        "pre_tokenizer": "ByteLevel(add_prefix_space=False)",
        "decoder": "ByteLevelDecoder()",
        "special_tokens": DEFAULT_SPECIAL_TOKENS,
        "tokenizer_sha256": compute_file_sha256(tok_json_path),
    }
    if metadata:
        config_record.update(metadata)

    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config_record, f, indent=2)

    return output_dir


def train_bpe_tokenizer(
    training_texts: List[str],
    vocab_size: int = 16384,
    save_path: Optional[Path] = None,
    special_tokens: Optional[List[str]] = None,
) -> Tokenizer:
    """Backward-compatible entry point for unit tests."""
    tok = train_custom_bpe_tokenizer(
        training_texts,
        vocab_size=vocab_size,
        special_tokens=special_tokens,
    )
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        tok.save(str(save_path))
    return tok


def main():
    """CLI to train candidate tokenizers specified in configs/tokenizer.yaml."""
    cfg_path = REPO_ROOT / "configs" / "tokenizer.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    train_jsonl = REPO_ROOT / cfg["train_jsonl"]
    save_root = REPO_ROOT / cfg["save_root"]
    special_tokens = cfg.get("special_tokens", DEFAULT_SPECIAL_TOKENS)

    print(f"Loading training texts from: {train_jsonl}")
    texts = load_train_split_texts(train_jsonl)
    print(f"Loaded {len(texts)} training documents.")

    for cand_name, cand_info in cfg["candidates"].items():
        v_size = cand_info["vocab_size"]
        print(f"\nTraining candidate [{cand_name}] (Vocab Size: {v_size:,})...")
        tok = train_custom_bpe_tokenizer(
            training_texts=texts,
            vocab_size=v_size,
            special_tokens=special_tokens,
            min_frequency=cand_info.get("min_frequency", 2),
        )
        saved_dir = save_tokenizer_artifacts(
            tokenizer=tok,
            version_id=cand_name,
            output_dir=save_root,
            metadata={"description": cand_info.get("description", "")},
        )
        print(f"✅ [{cand_name}] trained & saved to: {saved_dir} (Vocab: {tok.get_vocab_size():,})")


if __name__ == "__main__":
    main()
