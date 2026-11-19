import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))

from src.model.transformer import ModelConfig, DecoderOnlyTransformer

def analyze_config(name, cfg):
    m = DecoderOnlyTransformer(cfg)
    p = m.count_parameters()
    embed = m.tok_embeddings.weight.numel()
    total = p["total_parameters"]
    non_emb = p["non_embedding_parameters"]
    embed_pct = embed / total * 100
    print(f"=== {name} ===")
    print(f"  Configuration:    L={cfg.n_layers}, d_model={cfg.d_model}, n_heads={cfg.n_heads}, d_ff={cfg.d_ff}, vocab={cfg.vocab_size}")
    print(f"  Total parameters: {total:,} ({total/1e6:.2f}M)")
    print(f"  Embedding params: {embed:,} ({embed/1e6:.2f}M, {embed_pct:.1f}%)")
    print(f"  Non-embedding:    {non_emb:,} ({non_emb/1e6:.2f}M, {100-embed_pct:.1f}%)")
    return {"total": total, "embed": embed, "non_emb": non_emb, "embed_pct": embed_pct}

# 1. Compact L=8, d=384, d_ff=1536, vocab=16384
c_l8 = analyze_config(
    "Candidate 1: L=8, d=384 (Compact-25M candidate)",
    ModelConfig(vocab_size=16384, max_seq_len=512, d_model=384, n_layers=8, n_heads=6, d_ff=1536, activation="swiglu", tie_embeddings=True, norm_type="rmsnorm")
)

# 2. Compact L=6, d=384, d_ff=1536, vocab=16384
c_l6 = analyze_config(
    "Candidate 2: L=6, d=384 (Compact-20M candidate)",
    ModelConfig(vocab_size=16384, max_seq_len=512, d_model=384, n_layers=6, n_heads=6, d_ff=1536, activation="swiglu", tie_embeddings=True, norm_type="rmsnorm")
)

# 3. Standard Baseline L=8, d=512, d_ff=2048, vocab=16384
c_std16 = analyze_config(
    "Standard Baseline: L=8, d=512, vocab=16384 (Standard-42M)",
    ModelConfig(vocab_size=16384, max_seq_len=512, d_model=512, n_layers=8, n_heads=8, d_ff=2048, activation="swiglu", tie_embeddings=True, norm_type="rmsnorm")
)

# 4. Standard L=8, d=512, vocab=24576 (P3 Ablation)
c_std24 = analyze_config(
    "Standard Ablation (P3): L=8, d=512, vocab=24576 (Standard-46M)",
    ModelConfig(vocab_size=24576, max_seq_len=512, d_model=512, n_layers=8, n_heads=8, d_ff=2048, activation="swiglu", tie_embeddings=True, norm_type="rmsnorm")
)
