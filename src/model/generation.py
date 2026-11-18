"""Autoregressive text generation and decoding utilities."""

from typing import List
import torch


@torch.no_grad()
def generate_tokens(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int = 50,
    temperature: float = 0.7,
    top_k: int = 50,
    eos_token_id: int = 3,
) -> torch.Tensor:
    """Autoregressive token generation with temperature and top-k filtering."""
    model.eval()
    curr_ids = input_ids.clone()

    for _ in range(max_new_tokens):
        # Clip context window to max_seq_len if necessary
        cond_ids = curr_ids if curr_ids.shape[1] <= model.config.max_seq_len else curr_ids[:, -model.config.max_seq_len:]
        logits, _ = model(cond_ids)
        next_token_logits = logits[:, -1, :]

        if temperature <= 1e-4:
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        else:
            scaled_logits = next_token_logits / temperature
            if top_k > 0:
                v, _ = torch.topk(scaled_logits, min(top_k, scaled_logits.size(-1)))
                scaled_logits[scaled_logits < v[:, [-1]]] = -float("Inf")
            probs = torch.softmax(scaled_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        curr_ids = torch.cat([curr_ids, next_token], dim=1)
        if (next_token == eos_token_id).all():
            break

    return curr_ids
