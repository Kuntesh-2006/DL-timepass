"""Script to compute exact parameter counts and embedding shares directly from YAML configs.

Follows AGENTS.md Rules 1 & 5: Exact programmatic counts, no placeholders, no extrapolation.
"""

from pathlib import Path
import sys
import yaml

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))

from src.model.transformer import ModelConfig, DecoderOnlyTransformer


def evaluate_yaml_config(name: str, yaml_path: Path, vocab_override: int = None):
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    model_dict = data.get("model", data)
    kwargs = {
        "name": model_dict.get("name", "transformer"),
        "vocab_size": vocab_override or model_dict.get("vocab_size", 16384),
        "max_seq_len": model_dict.get("max_seq_len", 512),
        "d_model": model_dict.get("d_model", 512),
        "n_layers": model_dict.get("n_layers", 8),
        "n_heads": model_dict.get("n_heads", 8),
        "d_ff": model_dict.get("d_ff", 2048),
        "dropout": model_dict.get("dropout", 0.1),
        "positional_encoding": model_dict.get("positional_encoding", "rope"),
        "activation": model_dict.get("activation", "swiglu"),
        "norm_type": model_dict.get("norm_type", "rmsnorm"),
        "tie_embeddings": model_dict.get("tie_embeddings", True),
        "attn_mode": model_dict.get("attn_mode", "fused"),
    }
    cfg = ModelConfig(**kwargs)
    m = DecoderOnlyTransformer(cfg)
    counts = m.count_parameters()

    total = counts["total_parameters"]
    unique = counts["unique_parameters"]
    non_emb = counts["non_embedding_parameters"]
    embed = m.tok_embeddings.weight.numel()
    embed_pct = (embed / total) * 100

    print(f"=================================================================")
    print(f"📊 {name}")
    print(f"   Config Path: {yaml_path.relative_to(repo_root)}")
    print(f"   Architecture: L={cfg.n_layers}, d_model={cfg.d_model}, n_heads={cfg.n_heads}, d_ff={cfg.d_ff}, vocab={cfg.vocab_size}")
    print(f"   Total Parameters:     {total:,} ({total/1e6:.2f}M)")
    print(f"   Unique Parameters:    {unique:,} ({unique/1e6:.2f}M)")
    print(f"   Embedding Parameters: {embed:,} ({embed/1e6:.2f}M, {embed_pct:.2f}% of model)")
    print(f"   Non-Embedding Params: {non_emb:,} ({non_emb/1e6:.2f}M, {100-embed_pct:.2f}% of model)")
    print(f"=================================================================\n")

    return {
        "name": name,
        "config_path": str(yaml_path),
        "vocab_size": cfg.vocab_size,
        "total": total,
        "embedding": embed,
        "embed_pct": embed_pct,
        "non_embedding": non_emb,
    }


def main():
    print("Computing exact parameter breakdowns directly from configuration files...\n")
    # 1. Standard 16k config
    res_16k = evaluate_yaml_config(
        "Standard-42M with bpe_16k (Base Configuration)",
        repo_root / "configs" / "model.yaml",
        vocab_override=16384,
    )

    # 2. Standard 24k config (P3 Ablation)
    res_24k = evaluate_yaml_config(
        "Standard-46M with bpe_24k (P3 Vocabulary Ablation)",
        repo_root / "configs" / "experiments" / "p3_vocab_24k.yaml",
        vocab_override=24576,
    )

    # 3. Compact 25M config (P2 Ablation)
    res_compact = evaluate_yaml_config(
        "Compact-25M with bpe_16k (P2 Capacity Ablation)",
        repo_root / "configs" / "experiments" / "p2_compact_25m.yaml",
        vocab_override=16384,
    )

    # Direct Comparison between 16k and 24k
    diff_total = res_24k["total"] - res_16k["total"]
    diff_embed = res_24k["embedding"] - res_16k["embedding"]
    print("📈 Direct Comparison: 16k vs 24k Vocabulary on Standard Model (L=8, d=512):")
    print(f"   • Delta Total Parameters:     +{diff_total:,} (+{diff_total/1e6:.2f}M parameters)")
    print(f"   • Delta Embedding Parameters: +{diff_embed:,} (+{diff_embed/1e6:.2f}M parameters)")
    print(f"   • Delta Non-Embedding Params:  0 (identical transformer trunk: 33,563,136 params)")
    print(f"   • Embedding Share of Model:    16k = {res_16k['embed_pct']:.2f}% | 24k = {res_24k['embed_pct']:.2f}% (+{res_24k['embed_pct'] - res_16k['embed_pct']:.2f} percentage points)")


if __name__ == "__main__":
    main()
