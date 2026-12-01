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
    repetition_penalty: float = 1.0,
) -> torch.Tensor:
    """Autoregressive generation supporting greedy, temperature, top-k, and nucleus sampling."""
    model.eval()
    curr_ids = input_ids.clone()
    b = curr_ids.shape[0]

    max_len = getattr(model.config, "max_seq_len", 512)
    # Ensure prompt length does not exceed maximum sequence capacity
    if curr_ids.shape[1] >= max_len:
        curr_ids = curr_ids[:, -max_len:]
    prompt_len = curr_ids.shape[1]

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

        if repetition_penalty is not None and repetition_penalty > 1.0 and curr_ids.shape[1] > prompt_len:
            for row_idx in range(b):
                seen_tokens = curr_ids[row_idx, prompt_len:].unique()
                score = next_token_logits[row_idx, seen_tokens]
                next_token_logits[row_idx, seen_tokens] = torch.where(
                    score < 0, score * repetition_penalty, score / repetition_penalty
                )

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


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from tokenizers import Tokenizer
    from src.model.transformer import DecoderOnlyTransformer, ModelConfig

    parser = argparse.ArgumentParser(description="Model Token Generation CLI (M1 / M2)")
    parser.add_argument("--system", type=str, choices=["m1", "m2"], default="m2", help="Model system: m1 (base) or m2 (SFT)")
    parser.add_argument("--prompt", type=str, default="Explain the purpose of backpropagation in deep neural networks:", help="Prompt text")
    parser.add_argument("--max_tokens", type=int, default=35, help="Maximum new tokens")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0.0 for greedy)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok_path = Path("artifacts/tokenizer/bpe_16k/tokenizer.json")
    tokenizer = Tokenizer.from_file(str(tok_path))

    ckpt_file = Path(
        "artifacts/checkpoints/checkpoint_m2_best.pt"
        if args.system == "m2"
        else "artifacts/checkpoints/checkpoint_m1_best.pt"
    )
    if not ckpt_file.exists():
        raise FileNotFoundError(
            f"Requested {args.system.upper()} checkpoint not found: '{ckpt_file}'."
        )
    ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
    config = ModelConfig(**ckpt["model_config"])
    model = DecoderOnlyTransformer(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    if args.system == "m2":
        formatted_prompt = (
            "<|system|>\n"
            "You are an undergraduate machine learning tutor. "
            "Provide clear, accurate, and syllabus-aligned explanations.<eos>\n"
            f"<|user|>\n{args.prompt}<eos>\n"
            "<|assistant|>\n"
        )
    else:
        formatted_prompt = args.prompt

    input_ids = torch.tensor([tokenizer.encode(formatted_prompt).ids], device=device)
    output_ids = generate_tokens(
        model,
        input_ids=input_ids,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
    )
    generated_text = tokenizer.decode(output_ids[0].cpu().tolist())

    print("=" * 60)
    print(f"GENERATION RESULT ({args.system.upper()} on {device.upper()})")
    print("=" * 60)
    print(f"Prompt:\n{args.prompt}\n")
    print(f"Generated Output:\n{generated_text}")
    print("=" * 60)

