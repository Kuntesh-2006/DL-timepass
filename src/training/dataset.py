"""Sharded binary token dataset loader for pure PyTorch training."""

from pathlib import Path
from typing import Optional, Tuple, Union
import numpy as np
import torch
from torch.utils.data import Dataset


class BinaryTokenDataset(Dataset):
    """Memory-mapped dataset reading fixed-length sequences from binary token shards."""

    def __init__(
        self,
        shard_path: Union[str, Path],
        seq_len: int = 512,
        dtype: np.dtype = np.uint16,
        max_samples: Optional[int] = None,
    ):
        self.shard_path = Path(shard_path)
        if not self.shard_path.exists():
            raise FileNotFoundError(f"Binary token shard not found: {self.shard_path}")

        self.seq_len = seq_len
        self.dtype = dtype

        # Memory-map the binary shard for zero-copy high-performance I/O
        self.tokens = np.memmap(self.shard_path, dtype=self.dtype, mode="r")
        total_tokens = len(self.tokens)

        # Number of non-overlapping full sequences
        self.num_sequences = total_tokens // self.seq_len
        if max_samples is not None:
            self.num_sequences = min(self.num_sequences, max_samples)

    def __len__(self) -> int:
        return self.num_sequences

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if idx < 0 or idx >= self.num_sequences:
            raise IndexError(f"Index {idx} out of bounds for dataset with {self.num_sequences} sequences.")

        start = idx * self.seq_len
        end = start + self.seq_len
        seq = torch.from_numpy(self.tokens[start:end].astype(np.int64))

        # Model forward internally shifts targets[:, 1:] against logits[:, :-1]
        return seq, seq.clone()
