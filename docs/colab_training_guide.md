# Google Colab GPU Pretraining Execution Guide

**Audience:** ML Engineering Team  
**Hardware Target:** Google Colab NVIDIA T4 (16GB VRAM) or NVIDIA L4 (24GB VRAM)  
**Governance:** Zero data synthesis, full Drive checkpoint persistence, no lost training progress.

---

## 1. Asset Preparation & Upload Protocol (PC to Google Drive)

Before starting the Colab session, upload the token shards, tokenizer files, and configurations directly from your local PC to Google Drive into the folder:
```
Google Drive/
└── MyDrive/
    └── domain-llm-agent/
        ├── artifacts/
        │   └── tokenizer/
        │       └── bpe_16k/
        │           ├── config.json               (589 B)
        │           ├── special_tokens_map.json   (648 B)
        │           ├── tokenizer.json            (1.09 MB)
        │           └── vocab.json                (323 KB)
        ├── configs/
        │   ├── model.yaml                        (1.39 KB)
        │   ├── train.yaml                        (2.09 KB)
        │   └── experiments/
        │       ├── main_run.yaml                 (1.21 KB)
        │       ├── p1_general_only.yaml          (1.09 KB)
        │       ├── p1_mixed.yaml                 (1.13 KB)
        │       ├── p2_compact_25m.yaml           (1.32 KB)
        │       ├── p3_vocab_24k.yaml             (1.49 KB)
        │       └── p4_context_256.yaml           (1.20 KB)
        ├── data/
        │   └── processed/
        │       └── shards/
        │           ├── train_tokens.bin          (~16.01 MB for 8.39M tokens)
        │           ├── val_tokens.bin            (~1.43 MB for 752k tokens)
        │           ├── test_tokens.bin           (~1.64 MB for 861k tokens)
        │           └── token_shards_manifest.json (~1.26 KB)
        └── checkpoints/                          (Initially empty; training saves checkpoints here)
```

**Total Upload Footprint:** **~20.5 MB** (Uploads in $< 10$ seconds).

---

## 2. Google Colab Execution Notebook Cells

### Cell 1: Mount Google Drive
```python
from google.colab import drive
import os

drive.mount('/content/drive')
drive_root = '/content/drive/MyDrive/domain-llm-agent'

# Verify required uploaded files exist on Drive
assert os.path.exists(f"{drive_root}/artifacts/tokenizer/bpe_16k/tokenizer.json"), "Missing tokenizer on Drive!"
assert os.path.exists(f"{drive_root}/configs/model.yaml"), "Missing configs on Drive!"
assert os.path.exists(f"{drive_root}/data/processed/shards/train_tokens.bin"), "Missing token shards on Drive!"
os.makedirs(f"{drive_root}/checkpoints", exist_ok=True)
print("✅ Google Drive connected and assets verified.")
```

### Cell 2: Clone Repository Code (Public or Private Repository)
For private repositories, use a GitHub Personal Access Token (PAT) with `repo` read access. You can either store it securely in Colab Secrets (the key icon on the left panel under name `GITHUB_PAT`) or paste it inline.

```python
# Option A: With Google Colab Secrets (Recommended)
from google.colab import userdata
try:
    github_pat = userdata.get('GITHUB_PAT')
    repo_url = f"https://{github_pat}@github.com/<your-org>/domain-llm-agent.git"
except Exception:
    # Option B: Public clone or manual PAT input
    repo_url = "https://github.com/<your-org>/domain-llm-agent.git"

!git clone {repo_url} /content/domain-llm-agent
%cd /content/domain-llm-agent

# Checkout the verified release commit or tag once frozen
# (e.g., git checkout v5.2-corpus-freeze or git checkout <commit-sha>)
!git checkout <final-commit-sha-or-tag>
!pip install -q -r requirements.txt
```

### Cell 3: Copy Token Shards and Tokenizer to Local Fast Storage
> [!IMPORTANT]
> **Do not symlink binary shards over Google Drive FUSE.**
> Google Drive FUSE filesystem has high random-read latency. Copying the ~20MB of shards directly to the local Colab NVMe/SSD (`/content/domain-llm-agent/data/processed/shards/`) takes $< 1$ second and guarantees maximum dataloading throughput.

```bash
# Create local directories
mkdir -p data/processed/shards
mkdir -p artifacts/tokenizer

# Fast local copy from Drive into Colab NVMe/RAM
cp /content/drive/MyDrive/domain-llm-agent/data/processed/shards/* data/processed/shards/
cp -r /content/drive/MyDrive/domain-llm-agent/artifacts/tokenizer/bpe_16k artifacts/tokenizer/

ls -lh data/processed/shards/
```

### Cell 4: Run Empirical Hardware Throughput Benchmark
```bash
# Verify GPU availability
nvidia-smi

# On NVIDIA T4: FP16 mixed precision is required (T4 Turing arch does not support native BF16)
# On NVIDIA L4 / A100: BF16 can be selected
python scripts/benchmark_throughput.py --device cuda:0 --precision fp16 --num-steps 30

# Persist benchmark results back to Google Drive
cp reports/tables/benchmark_cuda_*.csv /content/drive/MyDrive/domain-llm-agent/
```

### Cell 5: Dry-Run and Smoke Test Verification
Verify the entire execution pipeline, model construction, and flag parsing before launching long runs:

```bash
# Step 5a: Dry run (verifies configs, shard paths, and flags in 1 second without training)
python -m src.training.pretrain \
    --config configs/experiments/main_run.yaml \
    --checkpoint-dir /content/drive/MyDrive/domain-llm-agent/checkpoints \
    --dry-run

# Step 5b: 200-step smoke test (validates forward/backward pass, loss logging, and checkpointing to Drive)
python -m src.training.pretrain \
    --config configs/experiments/main_run.yaml \
    --checkpoint-dir /content/drive/MyDrive/domain-llm-agent/checkpoints/smoke_run \
    --smoke
```

### Cell 6: Launch Pretraining with Direct Google Drive Checkpoints
Checkpoints are written directly to Google Drive via `--checkpoint-dir`. If Colab disconnects, re-running the same command automatically resumes from `checkpoint_last.pt` on Drive with bitwise DataLoader state restoration.

```bash
python -m src.training.pretrain \
    --config configs/experiments/main_run.yaml \
    --checkpoint-dir /content/drive/MyDrive/domain-llm-agent/checkpoints
```
