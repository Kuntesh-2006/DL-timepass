"""Memmap shard dataloader with sequence packing, deterministic shuffling, and state resumption."""

from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple, Union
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


class ResumableShardDataLoader:
    """Deterministic, resumable data loader for memory-mapped token shards.

    Features:
    - Sequence packing: continuous token stream partitioned into seq_len blocks.
    - Input/target shift: pairs (seq, seq) matching model forward autoregressive shift.
    - Deterministic order: epoch-specific deterministic permutation seeded by seed + epoch.
    - Resumable data position: saves and restores epoch and batch_idx.
    """

    def __init__(
        self,
        shard_path: Union[str, Path],
        batch_size: int = 32,
        seq_len: int = 512,
        seed: int = 42,
        shuffle: bool = True,
        max_samples: Optional[int] = None,
        dtype: np.dtype = np.uint16,
    ):
        self.shard_path = Path(shard_path)
        if not self.shard_path.exists():
            raise FileNotFoundError(f"Shard not found: {self.shard_path}")

        self.batch_size = batch_size
        self.seq_len = seq_len
        self.seed = seed
        self.shuffle = shuffle
        self.dtype = dtype

        # Memmap array
        self.tokens = np.memmap(self.shard_path, dtype=self.dtype, mode="r")
        total_tokens = len(self.tokens)
        self.num_sequences = total_tokens // self.seq_len
        if max_samples is not None:
            self.num_sequences = min(self.num_sequences, max_samples)

        self.num_batches = self.num_sequences // self.batch_size
        if self.num_batches == 0 and self.num_sequences > 0:
            self.num_batches = 1  # Handle small smoke test batches

        self.epoch = 0
        self.batch_idx = 0
        self.total_steps_yielded = 0
        self._current_permutation = self._get_epoch_permutation(self.epoch)

    def _get_epoch_permutation(self, epoch: int) -> np.ndarray:
        if self.shuffle:
            rng = np.random.RandomState(self.seed + epoch)
            return rng.permutation(self.num_sequences)
        return np.arange(self.num_sequences)

    def __len__(self) -> int:
        return self.num_batches

    def state_dict(self) -> Dict[str, Any]:
        """Serialize exact data loading position."""
        return {
            "epoch": self.epoch,
            "batch_idx": self.batch_idx,
            "total_steps_yielded": self.total_steps_yielded,
            "seed": self.seed,
            "seq_len": self.seq_len,
            "batch_size": self.batch_size,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore exact data loading position."""
        self.epoch = state.get("epoch", 0)
        self.batch_idx = state.get("batch_idx", 0)
        self.total_steps_yielded = state.get("total_steps_yielded", 0)
        self._current_permutation = self._get_epoch_permutation(self.epoch)

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        while True:
            while self.batch_idx < self.num_batches:
                start_seq_idx = self.batch_idx * self.batch_size
                end_seq_idx = min(start_seq_idx + self.batch_size, self.num_sequences)

                batch_seq_indices = self._current_permutation[start_seq_idx:end_seq_idx]
                actual_b = len(batch_seq_indices)

                batch_inputs = np.empty((actual_b, self.seq_len), dtype=np.int64)
                for i, seq_idx in enumerate(batch_seq_indices):
                    tok_start = seq_idx * self.seq_len
                    batch_inputs[i] = self.tokens[tok_start : tok_start + self.seq_len]

                tensor_inputs = torch.from_numpy(batch_inputs)
                tensor_targets = tensor_inputs.clone()

                self.batch_idx += 1
                self.total_steps_yielded += 1

                yield tensor_inputs, tensor_targets

            # Advance to next epoch
            self.epoch += 1
            self.batch_idx = 0
            self._current_permutation = self._get_epoch_permutation(self.epoch)
