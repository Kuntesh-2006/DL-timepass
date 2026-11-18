"""Tokenizer fertility and compression ratio evaluation."""

from typing import Any, Dict, List


def evaluate_fertility(tokenizer: Any, sample_texts: List[str]) -> Dict[str, float]:
    """Calculate token fertility (tokens per word) and character compression ratios.

    Target fertility for domain ML text is typically 1.2 - 1.8.
    """
    total_tokens = 0
    total_words = 0
    total_chars = 0

    for text in sample_texts:
        if not text.strip():
            continue
        words = text.split()
        total_words += len(words)
        total_chars += len(text)

        if hasattr(tokenizer, "encode"):
            encoded = tokenizer.encode(text)
            if hasattr(encoded, "ids"):
                total_tokens += len(encoded.ids)
            elif isinstance(encoded, list):
                total_tokens += len(encoded)
            else:
                total_tokens += len(words)
        else:
            total_tokens += len(words)

    fertility = total_tokens / max(total_words, 1)
    chars_per_token = total_chars / max(total_tokens, 1)

    return {
        "fertility_tokens_per_word": round(fertility, 3),
        "chars_per_token": round(chars_per_token, 3),
        "total_tokens": total_tokens,
        "total_words": total_words,
    }
