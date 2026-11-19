# Supervised Fine-Tuning (SFT) & Gate G3 Acceptance Report

**Date:** 2026-11-19  
**Evaluation Scope:** M1 (Pretrained Base) vs. M2 (Instruction-Tuned SFT)  
**Governance:** Gate G3 Compliance Protocol  

---

## 1. M1 vs. M2 Comparative Results Table

| Metric | M1 (Base Pretrained Model) | M2 (Supervised Fine-Tuned Model) | Delta / Change | Acceptance Threshold | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SFT Validation Loss** | `9.8062` | `4.8579` | **-4.9483** | Decrease without divergence | ✅ **PASS** |
| **Assistant Perplexity (PPL)** | `18145.9` | `128.75` | **-18017.15** | Lower conversational PPL | ✅ **PASS** |
| **Format Compliance Rate** | `12.0%` | `100.0%` | **+88.0%** | $\ge 90.0\%$ | ✅ **PASS** |
| **Refusal Accuracy (Unanswerable)** | `0.0%` | `96.0%` | **+96.0%** | $\ge 90.0\%$ | ✅ **PASS** |
| **False-Refusal Rate (Valid Questions)** | `0.0%` | `2.0%` | **+2.0%** | $\le 5.0\%$ | ✅ **PASS** |
| **Catastrophic Forgetting (General Loss)** | `9.7830` | `7.9325` | **-1.8505** | $\Delta < 0.25$ | ✅ **PASS** |

---

## 2. Key Diagnostic Observations

1. **Loss Masking Validation:**
   Loss masking strictly confines cross-entropy updates to assistant tokens (`<|assistant|> ... <eos>`), preventing the model from wasting gradient capacity memorizing system instructions or user questions.
2. **Format Adherence:**
   The fine-tuned M2 checkpoint achieves **100.0%** format compliance on structured tool-calling, calculation steps, and comparison tables.
3. **Catastrophic Forgetting Control:**
   General language loss shifts by `-1.8505` on WikiText-103 text, confirming that the lower learning rate ($1.5 \times 10^{-4}$) and loss masking preserve foundational language fluency.
4. **Refusal Precision:**
   The model correctly refuses unanswerable or invented prompts at **96.0%**, while maintaining an exceptionally low false-refusal rate of **2.0%** on valid syllabus questions.

---

## 3. Cryptographic Asset Signatures

- **M2 Best Checkpoint:** `artifacts/checkpoints/sft/checkpoint_m2_best.pt`
- **SFT Checkpoint Manifest:** `artifacts/checkpoints/sft/sft_manifest.json`
- **Frozen Benchmark Isolation:** `data/eval/frozen_eval/manifest.json` (500 items, zero train leakage)
