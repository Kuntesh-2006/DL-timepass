"""Unit tests for BPE tokenizer training, evaluation, special token stability, and roundtrip preservation (Rule 1, 7 & 9).

Rules:
- Rule 1: Custom trained tokenizer on approved domain training split.
- Rule 7: Trained on train split only.
- Rule 9: Deterministic training and stable special token IDs.
"""

from pathlib import Path
import numpy as np
import pytest
from tokenizers import Tokenizer

from src.tokenizer.evaluate_tokenizer import (
    evaluate_domain_fragmentation,
    evaluate_fertility,
    evaluate_roundtrip_accuracy,
    evaluate_unknown_rate,
    run_roundtrip_demonstrations,
)
from src.tokenizer.train_tokenizer import (
    DEFAULT_SPECIAL_TOKENS,
    train_bpe_tokenizer,
    train_custom_bpe_tokenizer,
)


def test_special_tokens_ids_stability():
    """Verify that all 10 reserved special tokens maintain identical fixed IDs (0..9)."""
    expected_ids = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<unk>": 3,
        "<|system|>": 4,
        "<|user|>": 5,
        "<|assistant|>": 6,
        "<|tool|>": 7,
        "<|observation|>": 8,
        "<|end_tool|>": 9,
    }

    sample_texts = [
        "Optimization of parameters using stochastic gradient descent.",
        "Deep convolutional networks learn hierarchical image representations.",
    ]
    tok = train_custom_bpe_tokenizer(sample_texts, vocab_size=300)

    for token_str, exp_id in expected_ids.items():
        actual_id = tok.token_to_id(token_str)
        assert actual_id == exp_id, f"Special token '{token_str}' ID mismatch: expected {exp_id}, got {actual_id}."


def test_encode_decode_roundtrip_lossless():
    """Verify exact round-trip reconstruction on formulas, code, and educational text."""
    sample_texts = [
        "Regularization with penalty $\\lambda ||w||_2^2$ prevents model weights from overfitting.",
        "def forward(self, x: torch.Tensor) -> torch.Tensor:\n    return self.layer(x)\n",
        "| Metric | Formula | Score |\n| Accuracy | TP + TN / Total | 0.95 |\n",
    ]
    tok = train_custom_bpe_tokenizer(sample_texts, vocab_size=500)

    for text in sample_texts:
        enc = tok.encode(text)
        dec = tok.decode(enc.ids, skip_special_tokens=False)
        assert dec == text, f"Roundtrip failed for text:\n{text}\nDecoded:\n{dec}"


def test_deterministic_training():
    """Verify that training on identical text corpus produces 100% identical vocabulary mappings."""
    texts = [
        "Support vector machines construct hyperplanes in high dimensional space.",
        "Principal component analysis performs orthogonal linear transformation.",
        "K-means clustering minimizes within-cluster sum of squared distances.",
    ]

    tok1 = train_custom_bpe_tokenizer(texts, vocab_size=200)
    tok2 = train_custom_bpe_tokenizer(texts, vocab_size=200)

    assert tok1.get_vocab() == tok2.get_vocab(), "Vocabulary mismatch between deterministic training runs!"
    assert tok1.get_vocab_size() == tok2.get_vocab_size()


def test_unseen_paragraph_with_code_and_domain_terms():
    """Verify that unseen text with code, LaTeX formulas, and unseen ML terms round-trips with zero unknown tokens."""
    train_texts = [
        "Linear regression models continuous targets using ordinary least squares optimization.",
        "Logistic regression models binary classifications using cross-entropy loss gradients.",
    ]
    tok = train_custom_bpe_tokenizer(train_texts, vocab_size=300)

    unseen_text = (
        "In modern deep learning architectures, multi-head self-attention mechanisms compute:\n"
        "$$\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V$$\n"
        "```python\n"
        "attn_weights = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)\n"
        "```\n"
        "Unseen non-ASCII characters: é, ç, π, ∑, and Greek symbol λ are handled via byte fallback."
    )

    enc = tok.encode(unseen_text)
    dec = tok.decode(enc.ids, skip_special_tokens=False)

    # 1. Round-trip must be 100% exact
    assert dec == unseen_text, "Lossless reconstruction failed on unseen paragraph with code and math!"

    # 2. Unknown token rate must be strictly 0 (byte-level fallback prevents any <unk>)
    unk_id = tok.token_to_id("<unk>")
    assert unk_id not in enc.ids, "Unseen characters triggered <unk> emission instead of byte fallback!"


def test_binary_shards_and_eos_boundaries():
    """Verify binary shards exist, have uint16 dtype, and contain valid <eos> document boundaries."""
    manifest_path = Path("data/manifests/token_shards_manifest.json")
    if not manifest_path.exists():
        pytest.skip("Token shards manifest not generated yet. Run evaluate_tokenizer first.")

    import json
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.loads(f.read())

    assert manifest["dtype"] == "uint16"
    assert manifest["eos_id"] == 2

    # Check train shard
    train_info = manifest["shards"]["train"]
    train_bin = Path(train_info["file_path"])
    assert train_bin.exists()

    # Load with memmap
    tokens = np.fromfile(str(train_bin), dtype=np.uint16)
    assert len(tokens) == train_info["num_tokens"]

    # Assert that <eos> (ID 2) appears at least once per document
    eos_count = int(np.sum(tokens == 2))
    assert eos_count >= train_info["num_documents"]
