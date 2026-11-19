"""Autoregressive text generation and decoding algorithms in pure PyTorch (Rule 3).

Supports:
- Greedy decoding
- Temperature scaling
- Top-K sampling
- Nucleus (Top-P) sampling
- Key-Value (KV) cache acceleration
- Early termination at <eos> or maximum token budget.
"""

from typing import List, Optional
import torch
import torch.nn.functional as F


def top_k_top_p_filtering(
    logits: torch.Tensor,
    top_k: int = 0,
    top_p: float = 1.0,
    filter_value: float = -float("Inf"),
) -> torch.Tensor:
    """Filter a distribution of logits using top-k and/or nucleus (top-p) filtering."""
    logits = logits.clone()

    # 1. Top-K filtering
    if top_k > 0:
        top_k = min(max(top_k, 1), logits.size(-1))
        # Remove all tokens with a probability less than the last token of the top-k
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits[indices_to_remove] = filter_value

    # 2. Nucleus (Top-P) filtering
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # Remove tokens with cumulative probability above the threshold
        sorted_indices_to_remove = cumulative_probs > top_p
        # Shift the indices to the right to keep also the first token above the threshold
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        # Scatter sorted tensors to original indexing
        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        logits[indices_to_remove] = filter_value

    return logits


@torch.no_grad()
def generate_tokens(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int = 50,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.9,
    eos_token_id: int = 2,
    use_cache: bool = True,
) -> torch.Tensor:
    """Autoregressive generation supporting greedy, temperature, top-k, and nucleus sampling."""
    model.eval()
    curr_ids = input_ids.clone()
    b = curr_ids.shape[0]

    max_len = getattr(model.config, "max_seq_len", 512)
    # Ensure prompt length does not exceed maximum sequence capacity
    if curr_ids.shape[1] >= max_len:
        curr_ids = curr_ids[:, -max_len:]

    kv_caches = None

    for _ in range(max_new_tokens):
        if curr_ids.shape[1] >= max_len:
            break

        # Determine tokens to pass to model
        if use_cache and kv_caches is not None:
            # Pass only the newly generated token
            model_input = curr_ids[:, -1:]
        else:
            # Pass entire sequence (clipped to max_seq_len if necessary)
            max_len = model.config.max_seq_len
            model_input = curr_ids if curr_ids.shape[1] <= max_len else curr_ids[:, -max_len:]

        if use_cache:
            logits, _, new_kv_caches, _ = model(model_input, kv_caches=kv_caches, use_cache=True)
            kv_caches = new_kv_caches
        else:
            out = model(model_input)
            logits = out[0] if isinstance(out, tuple) else out

        # Focus on next token logits (last position)
        next_token_logits = logits[:, -1, :].clone()

        if temperature <= 1e-4:
            # Pure greedy decoding
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        else:
            scaled_logits = next_token_logits / temperature
            filtered_logits = top_k_top_p_filtering(scaled_logits, top_k=top_k, top_p=top_p)
            probs = F.softmax(filtered_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        curr_ids = torch.cat([curr_ids, next_token], dim=1)

        # Stop condition: check if all batch instances have emitted <eos>
        if eos_token_id is not None and (next_token == eos_token_id).all():
            break

    return curr_ids
