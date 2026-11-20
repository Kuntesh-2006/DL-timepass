"""Prepare shards for pretraining ablation experiments P1-P4.

Creates:
1. data/processed/shards/general_only/train_tokens.bin (16k BPE, general stream only)
2. data/processed/shards/val_domain_tokens.bin (16k BPE, domain+code streams only)
3. data/processed/shards/val_general_tokens.bin (16k BPE, general stream only)
4. data/processed/shards/bpe_24k/train_tokens.bin (24k BPE, all streams)
5. data/processed/shards/bpe_24k/val_tokens.bin (24k BPE, all streams)
6. data/processed/shards/bpe_24k/val_domain_tokens.bin (24k BPE)
7. data/processed/shards/bpe_24k/val_general_tokens.bin (24k BPE)
8. artifacts/tokenizer/val_byte_counts.json (exact raw UTF-8 bytes for BPB computation)
"""

import json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

repo_root = Path(__file__).resolve().parent.parent

def main():
    print("Preparing ablation shards...")
    tok16_path = repo_root / "artifacts" / "tokenizer" / "bpe_16k" / "tokenizer.json"
    tok24_path = repo_root / "artifacts" / "tokenizer" / "bpe_24k" / "tokenizer.json"

    tokenizer_16k = Tokenizer.from_file(str(tok16_path))
    tokenizer_24k = Tokenizer.from_file(str(tok24_path))

    train_jsonl = repo_root / "data" / "processed" / "train.jsonl"
    val_jsonl = repo_root / "data" / "processed" / "val.jsonl"

    gen_dir = repo_root / "data" / "processed" / "shards" / "general_only"
    gen_dir.mkdir(parents=True, exist_ok=True)
    bpe24_dir = repo_root / "data" / "processed" / "shards" / "bpe_24k"
    bpe24_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = repo_root / "data" / "processed" / "shards"

    # 1. Read Train Records
    print("Reading train.jsonl...")
    train_gen_texts = []
    train_all_texts = []
    with open(train_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            txt = rec["text"]
            train_all_texts.append(txt)
            if rec.get("stream") == "general":
                train_gen_texts.append(txt)

    print(f"Train total texts: {len(train_all_texts):,} | General texts: {len(train_gen_texts):,}")

    # 2. Read Val Records
    print("Reading val.jsonl...")
    val_domain_texts = []
    val_general_texts = []
    val_all_texts = []
    with open(val_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            txt = rec["text"]
            val_all_texts.append(txt)
            if rec.get("stream") == "general":
                val_general_texts.append(txt)
            else:
                val_domain_texts.append(txt)

    print(f"Val total: {len(val_all_texts):,} | Domain: {len(val_domain_texts):,} | General: {len(val_general_texts):,}")

    # Record byte counts for exact BPB calculation
    total_val_bytes = sum(len(t.encode("utf-8")) for t in val_all_texts)
    dom_val_bytes = sum(len(t.encode("utf-8")) for t in val_domain_texts)
    gen_val_bytes = sum(len(t.encode("utf-8")) for t in val_general_texts)
    byte_stats = {
        "total_val_bytes": total_val_bytes,
        "domain_val_bytes": dom_val_bytes,
        "general_val_bytes": gen_val_bytes,
    }
    with open(repo_root / "artifacts" / "tokenizer" / "val_byte_counts.json", "w", encoding="utf-8") as f:
        json.dump(byte_stats, f, indent=2)
    print(f"Total Val Bytes: {total_val_bytes:,} (Domain: {dom_val_bytes:,}, General: {gen_val_bytes:,})")

    # Helper function to encode texts to bin
    def encode_and_save(texts, tokenizer, out_bin: Path):
        print(f"Encoding {len(texts):,} texts to {out_bin.name}...")
        token_lists = []
        eos_id = tokenizer.token_to_id("<|eos|>") or 3
        for t in texts:
            enc = tokenizer.encode(t)
            token_lists.extend(enc.ids)
            token_lists.append(eos_id)
        arr = np.array(token_lists, dtype=np.uint16)
        with open(out_bin, "wb") as f:
            f.write(arr.tobytes())
        print(f"  ✓ Saved {len(arr):,} tokens ({out_bin.stat().st_size:,} bytes) to {out_bin.name}")
        return len(arr)

    # 16k shards
    encode_and_save(train_gen_texts, tokenizer_16k, gen_dir / "train_tokens.bin")
    encode_and_save(val_domain_texts, tokenizer_16k, shards_dir / "val_domain_tokens.bin")
    encode_and_save(val_general_texts, tokenizer_16k, shards_dir / "val_general_tokens.bin")

    # 24k shards
    encode_and_save(train_all_texts, tokenizer_24k, bpe24_dir / "train_tokens.bin")
    encode_and_save(val_all_texts, tokenizer_24k, bpe24_dir / "val_tokens.bin")
    encode_and_save(val_domain_texts, tokenizer_24k, bpe24_dir / "val_domain_tokens.bin")
    encode_and_save(val_general_texts, tokenizer_24k, bpe24_dir / "val_general_tokens.bin")

    print("\n✅ All ablation shards and validation splits successfully generated!")

if __name__ == "__main__":
    main()
