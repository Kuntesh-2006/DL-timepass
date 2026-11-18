"""Document-level splitting before chunking and tokenizing (Rule 7)."""

import random
from typing import Dict, List, Tuple


def document_level_split(
    documents: List[Dict[str, str]],
    train_ratio: float = 0.85,
    val_ratio: float = 0.075,
    test_ratio: float = 0.075,
    seed: int = 42,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]]]:
    """Split documents at the full document boundary BEFORE chunking or tokenizing.

    Rule 7: Split by source document BEFORE chunking and tokenizing.
    Tokenizer is trained on the train split only.
    """
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-5, "Ratios must sum to 1.0"

    rng = random.Random(seed)
    shuffled = list(documents)
    rng.shuffle(shuffled)

    n = len(shuffled)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    train_docs = shuffled[:train_end]
    val_docs = shuffled[train_end:val_end]
    test_docs = shuffled[val_end:]

    return train_docs, val_docs, test_docs
