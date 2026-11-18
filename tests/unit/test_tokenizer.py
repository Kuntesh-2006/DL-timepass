"""Unit tests for BPE tokenizer training and evaluation (Rules 1 & 7)."""

from src.tokenizer.evaluate_tokenizer import evaluate_fertility
from src.tokenizer.train_tokenizer import train_bpe_tokenizer


def test_train_and_evaluate_bpe_tokenizer(tmp_path):
    """Test custom tokenizer training exclusively on domain corpus."""
    texts = [
        "Support vector machines construct hyperplanes in high dimensional space.",
        "Principal component analysis performs orthogonal linear transformation.",
        "K-means clustering minimizes within-cluster sum of squared distances.",
    ]

    save_file = tmp_path / "test_vocab.json"
    tok = train_bpe_tokenizer(texts, vocab_size=100, save_path=save_file)
    assert tok is not None

    stats = evaluate_fertility(tok, texts)
    assert "fertility_tokens_per_word" in stats
    assert stats["fertility_tokens_per_word"] > 0
