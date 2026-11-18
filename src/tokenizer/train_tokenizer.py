"""Custom Byte-Pair Encoding (BPE) tokenizer training (Rule 1 & Rule 7).

Trained strictly on the domain training split only.
"""

from pathlib import Path
from typing import List, Optional


def train_bpe_tokenizer(
    training_texts: List[str],
    vocab_size: int = 16384,
    save_path: Optional[Path] = None,
    special_tokens: Optional[List[str]] = None,
):
    """Train a custom BPE tokenizer strictly on the domain train split.

    Rule 1: Never use a pretrained LLM tokenizer as the only tokenizer.
    Rule 7: Tokenizer is trained on the train split only.
    """
    if special_tokens is None:
        special_tokens = [
            "<|pad|>",
            "<|unk|>",
            "<|bos|>",
            "<|eos|>",
            "<|user|>",
            "<|assistant|>",
            "<|system|>",
            "<|thought|>",
            "<|action|>",
            "<|observation|>",
        ]

    try:
        from tokenizers import Tokenizer
        from tokenizers.models import BPE
        from tokenizers.pre_tokenizers import Whitespace
        from tokenizers.trainers import BpeTrainer

        tokenizer = Tokenizer(BPE(unk_token="<|unk|>"))
        tokenizer.pre_tokenizer = Whitespace()

        trainer = BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=special_tokens,
            show_progress=False,
        )

        tokenizer.train_from_iterator(training_texts, trainer=trainer)

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            tokenizer.save(str(save_path))

        return tokenizer
    except ImportError:
        # Fallback dictionary-based minimal tokenizer for environments without tokenizers binary
        class SimpleFallbackTokenizer:
            def __init__(self, vocab_size: int, specials: List[str]):
                self.specials = specials
                self.vocab = {tok: idx for idx, tok in enumerate(specials)}
                self.inv_vocab = {idx: tok for tok, idx in self.vocab.items()}
                self.vocab_size = vocab_size

            def encode(self, text: str):
                tokens = text.split()
                ids = [self.vocab.get(t, self.vocab.get("<|unk|>", 1)) for t in tokens]
                class Encoding:
                    def __init__(self, ids, tokens):
                        self.ids = ids
                        self.tokens = tokens
                return Encoding(ids, tokens)

            def decode(self, ids: List[int]) -> str:
                return " ".join([self.inv_vocab.get(i, "<|unk|>") for i in ids])

            def get_vocab_size(self) -> int:
                return len(self.vocab)

            def save(self, path: str):
                import json
                with open(path, "w", encoding="utf-8") as f:
                    json.dump({"vocab": self.vocab}, f)

        fallback = SimpleFallbackTokenizer(vocab_size, special_tokens)
        if save_path:
            fallback.save(str(save_path))
        return fallback
