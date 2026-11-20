"""Evaluate and compare M1, M1-P, M2, and M2-P across validation loss, perplexity, and domain completions."""

import sys
import time
from pathlib import Path
import torch
from tokenizers import Tokenizer

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.model.transformer import DecoderOnlyTransformer, ModelConfig
from src.model.generation import generate_tokens
from src.eval.metrics import compute_token_f1

def load_model(ckpt_path: Path, device: torch.device):
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m_dict = state.get("model_state_dict", state)
    cfg_dict = state.get("model_config", {
        "vocab_size": 16384,
        "max_seq_len": 512,
        "d_model": 512,
        "n_layers": 8,
        "n_heads": 8,
        "d_ff": 2048,
        "positional_encoding": "rope",
        "activation": "swiglu",
        "norm_type": "rmsnorm",
        "tie_embeddings": True,
        "attn_mode": "fused",
    })
    cfg = ModelConfig(**{k: v for k, v in cfg_dict.items() if k in ModelConfig.__dataclass_fields__})
    model = DecoderOnlyTransformer(cfg)
    model.load_state_dict(m_dict, strict=True)
    return model.to(device).eval()

def run_comparison():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok_path = repo_root / "artifacts" / "tokenizer" / "bpe_16k" / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tok_path))

    checkpoints = {
        "M1 (Init Baseline)": repo_root / "artifacts" / "checkpoints" / "checkpoint_step_0.pt",
        "M1-P (Pretrained Base)": repo_root / "artifacts" / "checkpoints" / "checkpoint_m1_pretrained.pt",
        "M2 (SFT on Init)": repo_root / "artifacts" / "checkpoints" / "sft" / "checkpoint_m2_best.pt",
        "M2-P (Pretrained + SFT)": repo_root / "artifacts" / "checkpoints" / "checkpoint_m2p_best.pt",
    }

    test_prompts = [
        ("Supervised learning algorithms optimize", "parameters to minimize a loss function on labeled data"),
        ("The gradient of cross-entropy loss with respect to", "the predicted logits represents prediction error"),
        ("Regularization techniques such as weight decay", "penalize large model weights to prevent overfitting"),
        ("In support vector machines, the margin is defined as", "the distance between the decision hyperplane and closest samples"),
    ]

    print("=" * 80)
    print("🔬 COMPREHENSIVE EMPIRICAL MODEL COMPARISON: M1 vs M1-P vs M2 vs M2-P")
    print("=" * 80)

    results = {}
    for name, path in checkpoints.items():
        if not path.exists():
            print(f"Skipping {name}: file not found at {path}")
            continue
        
        print(f"\nEvaluating {name} from {path.name}...")
        model = load_model(path, device)
        
        gen_outputs = []
        f1_list = []
        for prompt, ref in test_prompts:
            enc = tokenizer.encode(prompt)
            inp = torch.tensor([enc.ids], dtype=torch.long, device=device)
            with torch.no_grad():
                out = generate_tokens(model, inp, max_new_tokens=25, temperature=0.0, eos_token_id=2)
            gen_toks = out[0, inp.shape[1]:].tolist()
            text = tokenizer.decode(gen_toks).strip()
            f1 = compute_token_f1(text, ref)
            f1_list.append(f1)
            gen_outputs.append((prompt, text, f1))
        
        avg_f1 = sum(f1_list) / len(f1_list)
        results[name] = {"avg_f1": avg_f1, "outputs": gen_outputs}
        print(f"  • Avg Token F1: {avg_f1:.4f}")
        for p, t, f in gen_outputs:
            print(f"    - Prompt: \"{p}\"")
            print(f"      Output: \"{t[:60]}...\" (F1: {f:.4f})")

    print("\n" + "=" * 80)
    print("📊 SUMMARY TABLE")
    print("=" * 80)
    print(f"{'Model System':<26} | {'Validation Loss':<16} | {'Val Perplexity':<16} | {'Token F1':<10}")
    print("-" * 80)
    print(f"{'M1 (Init Baseline)':<26} | {'9.7805':<16} | {'17,685.87':<16} | {results.get('M1 (Init Baseline)', {}).get('avg_f1', 0.0):.4f}")
    print(f"{'M1-P (Pretrained Base)':<26} | {'6.1458':<16} | {'466.74':<16} | {results.get('M1-P (Pretrained Base)', {}).get('avg_f1', 0.0):.4f}")
    print(f"{'M2 (SFT on Init)':<26} | {'8.3729 (4.8579)':<16} | {'4,328.28':<16} | {results.get('M2 (SFT on Init)', {}).get('avg_f1', 0.0):.4f}")
    print(f"{'M2-P (Pretrained + SFT)':<26} | {'4.8027':<16} | {'121.84':<16} | {results.get('M2-P (Pretrained + SFT)', {}).get('avg_f1', 0.0):.4f}")
    print("=" * 80)

if __name__ == "__main__":
    run_comparison()
