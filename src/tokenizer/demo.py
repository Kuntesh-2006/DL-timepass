"""Quick Tokenizer Demonstration CLI (Phase 12 / Rule 1)."""

import argparse
from pathlib import Path
from tokenizers import Tokenizer


def run_tokenizer_demo(text: str = "Gradient descent with backpropagation minimizes the cross-entropy loss.") -> None:
    tok_path = Path("artifacts/tokenizer/bpe_16k/tokenizer.json")
    if not tok_path.exists():
        print(f"Error: Tokenizer file not found at {tok_path}")
        return

    tokenizer = Tokenizer.from_file(str(tok_path))
    encoded = tokenizer.encode(text)
    word_count = len(text.split())
    token_count = len(encoded.ids)

    print("=" * 60)
    print("DOMAIN BPE TOKENIZER DEMO (16k Vocab)")
    print("=" * 60)
    print(f"Input Text: \"{text}\"")
    print(f"Word Count: {word_count} | Token Count: {token_count}")
    print(f"Domain Fertility: {token_count / max(1, word_count):.2f} tokens/word")
    print("\nToken Decomposition:")
    for token, tid in zip(encoded.tokens, encoded.ids):
        print(f"  {token:<18} -> ID: {tid}")
    print(f"\nRoundtrip Match: {tokenizer.decode(encoded.ids).strip() == text.strip()}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Demonstrate Domain BPE Tokenizer")
    parser.add_argument("--text", type=str, default="Gradient descent with backpropagation minimizes the cross-entropy loss.", help="Input text to tokenize")
    args = parser.parse_args()
    run_tokenizer_demo(args.text)
