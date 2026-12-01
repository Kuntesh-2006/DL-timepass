"""SFT Dataset Loader with Role-Based Chat Templating and Assistant Loss Masking.

Formats conversational turns using reserved special tokens:
  <|system|>\n{system}<eos>\n<|user|>\n{instruction}\n{input}<eos>\n<|assistant|>\n{response}<eos>

Applies loss masking by setting target labels of system, user prompt, and padding tokens to -100
so that CrossEntropyLoss(ignore_index=-100) computes loss strictly on assistant response tokens.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional
import torch
from torch.utils.data import Dataset
from tokenizers import Tokenizer


class SFTChatDataset(Dataset):
    """PyTorch Dataset for SFT with chat templating and assistant loss masking."""

    def __init__(
        self,
        jsonl_path: str,
        tokenizer: Tokenizer,
        max_seq_len: int = 512,
        pad_token_id: int = 0,
        eos_token_id: int = 2,
    ):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id

        self.records: List[Dict[str, Any]] = []
        path = Path(jsonl_path)
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        self.records.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records[idx]
        system_text = rec.get("system", "You are an undergraduate machine learning tutor.")
        instruction = rec.get("instruction", "")
        inp = rec.get("input", "")
        response = rec.get("response", "")

        user_content = f"{instruction}\n{inp}".strip() if inp else instruction

        # Construct prompt prefix and trailing assistant delimiter separately so
        # oversized user context can be truncated without losing <eos>\n<|assistant|>\n.
        prompt_prefix_str = f"<|system|>\n{system_text}<eos>\n<|user|>\n{user_content}"
        assistant_delim_str = "<eos>\n<|assistant|>\n"
        response_str = f"{response}<eos>"

        prefix_ids = self.tokenizer.encode(prompt_prefix_str).ids
        delim_ids = self.tokenizer.encode(assistant_delim_str).ids
        response_ids = self.tokenizer.encode(response_str).ids

        # Reserve space for assistant response (at least 32 tokens when max_seq_len >= 128,
        # and at least 2 tokens for tiny test windows) so every example has >= 1 target token.
        min_resp_budget = min(32, max(2, self.max_seq_len // 4))
        max_prefix_len = max(0, self.max_seq_len - min_resp_budget - len(delim_ids))
        if len(prefix_ids) > max_prefix_len:
            prefix_ids = prefix_ids[:max_prefix_len]

        prompt_ids = prefix_ids + delim_ids

        # Truncate response to fit remaining context budget while retaining <eos>.
        avail_resp = max(1, self.max_seq_len - len(prompt_ids))
        if len(response_ids) > avail_resp:
            response_ids = response_ids[:avail_resp]
            if response_ids[-1] != self.eos_token_id:
                response_ids[-1] = self.eos_token_id
        elif not response_ids:
            response_ids = [self.eos_token_id]

        input_ids = prompt_ids + response_ids
        # Loss mask: -100 on prompt tokens, real token IDs on response tokens
        labels = [-100] * len(prompt_ids) + list(response_ids)

        seq_len = len(input_ids)
        # Pad to max_seq_len
        pad_len = self.max_seq_len - seq_len
        if pad_len > 0:
            input_ids = input_ids + [self.pad_token_id] * pad_len
            labels = labels + [-100] * pad_len

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "seq_len": torch.tensor(seq_len, dtype=torch.long),
        }
