# Faculty Briefing Note: Token Budget & Pretraining Parameter Trade-offs

**Date:** 19 November 2026  
**Audience:** Course Instruction & Grading Faculty  
**Project:** Compact Domain-Specific Language Model (25–50M Parameters)  
**Status:** Ingestion & License Review Phase (Gate G1 / Phase 2 Review)

---

## 1. Executive Summary & Current Corpus Reality

Under strict intellectual property governance (Rule 6: verifiable licenses, zero unlicensed web scraping, commercial textbook exclusions, and exclusion of D2L pending faculty NC-license review), candidate sources have been audited for empirical volume and token yield under **Option A (Pure Permissive Open-Access Licensing: CC-BY-SA 4.0, BSD-3-Clause, CC0 1.0)** with **WikiText-103 capped at 6.0M tokens**:

| Stream Category | Planned Target Proportion | Option A Unique Tokens | Option A Stream Share | Approved Open Sources Included |
| :--- | :---: | :---: | :---: | :--- |
| **General Anchor** | $\sim 40\%$ | **6.00M tokens** | **44.0%** | Hugging Face `wikitext-103-raw-v1` article-level subsample (capped at strictly 6.0M tokens) |
| **Domain ML Core** | $\ge 50\%$ | **6.13M tokens** | **45.0%** | Audited Wikipedia Categories (1,649 articles: 4.23M), Scikit-Learn User Guide (0.60M), arXiv cs.LG/stat.ML abstracts (1.30M) |
| **Code & Formula** | $\le 20\%$ | **1.50M tokens** | **11.0%** | PyTorch and NumPy official user guides, beginner tutorials, autograd, and tensor broadcasting |
| **Total Clean Corpus** | **Baseline Mix** | **$\mathbf{13.63M\text{ tokens}}$** | **100.0%** | **Falls within Minimum Band (12M – 20M tokens)** |

> [!NOTE]
> In this baseline Option A mix, Domain ML Core constitutes **45.0%** of the total unique tokens, which falls slightly below the $\ge 50\%$ target. To bring the domain stream to $\ge 50\%$, an additional **$\sim 1.4\text{M}$ domain tokens** are required (proposals detailed in Section 3).

---

## 2. Token Yield Corrections (Dive into Deep Learning)

- **Previous Estimate:** An earlier draft colloquially cited D2L at ~6M tokens.
- **Empirical Correction:** The complete English edition of *Dive into Deep Learning* (22 chapters, markdown/notebooks) contains approximately **2,150,000 words**, corresponding to **$\approx 2.80\text{M}$ clean tokens**.
- **Licensing Constraint:** D2L text is licensed under **CC-BY-NC-SA 4.0** (Non-Commercial). It remains **BLOCKED** from active pretraining pending written faculty approval.

---

## 3. Governance Paths for Faculty Consideration

We present two clear governance options for faculty review:

### Path A: Maintain Pure Permissive Licensing (Option A Expanded)
- **Mechanism:** Maintain strict adherence to pure CC-BY-SA 4.0, BSD-3-Clause, and CC0 1.0. Completely exclude NC materials.
- **Expansion:** Supplement the domain core with additional technical Wikipedia categories (`Information_theory`, `Data_mining`, `Statistical_learning_theory`, `Numerical_linear_algebra`) and Wikibooks (*Machine Learning*, *Linear Algebra*) to add **$\sim 1.6\text{M}$ domain tokens**.
- **Corpus Outcome:** Total unique corpus reaches **$\sim 15.2\text{M}$ clean tokens** (General: 6.0M [39.5%], Domain: 7.7M [50.7%], Code: 1.5M [9.8%]), strictly achieving $\ge 50\%$ domain concentration without any Non-Commercial legal encumbrances.

### Path B: Formal Faculty Authorization for Educational Use of D2L
- **Mechanism:** Faculty provides written approval for academic, non-commercial ingestion of the D2L textbook chapters under CC-BY-NC-SA 4.0.
- **Corpus Outcome:** Adds **2.80M high-density domain tokens**, bringing Domain Core to **8.93M tokens (54.3%)** and total corpus to **$\sim 16.4\text{M}$ clean tokens** (General: 6.0M [36.5%], Domain: 8.9M [54.3%], Code: 1.5M [9.2%]).
- **Trade-off:** Directly binds the resulting student model weights to Non-Commercial educational use only.

---

## 4. Trade-off Matrix: Corpus Size, Model Capacity, Epochs, and Overfitting Risk

The table below presents realistic training configurations across the two candidate student architectures (**Compact-25M** vs. **Standard-42M**) and unique corpus sizes (~15M vs. ~18M tokens), detailing total tokens consumed, effective tokens-per-parameter ratios, and associated overfitting risks. Faculty and project stakeholders may select the preferred operating point:

| Configuration | Candidate Model Architecture | Unique Clean Corpus ($D_{\text{unique}}$) | Pretraining Epochs | Total Tokens Processed ($D_{\text{total}}$) | Tokens / Param Ratio ($D_{\text{total}} / N$) | Compute Budget (FLOPs $\approx 6ND$) | Overfitting Risk & Generalization Dynamics |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **C1: Single Pass Baseline** | **Standard-42M**<br>($L=8, d=512$) | $15.0\text{M}$ tokens | **1.0 Epoch** | $15.0\text{M}$ tokens | **0.36** | $3.77 \times 10^{15}$ | **Zero Overfitting Risk.** Every batch is unique. However, model remains under-trained relative to its representational capacity; loss will remain relatively high. |
| **C2: Moderate Standard** | **Standard-42M**<br>($L=8, d=512$) | $15.0\text{M}$ tokens | **2.0 – 3.0 Epochs** | $30.0\text{M} - 45.0\text{M}$ | **0.71 – 1.07** | $1.13 \times 10^{16}$ | **Low Overfitting Risk.** Standard academic baseline. Good exposure to core definitions; minimal memorization when trained with weight decay 0.1 and cosine decay. |
| **C3: Tier 1 Standard (Target)** | **Standard-42M**<br>($L=8, d=512$) | $15.0\text{M}$ tokens | **4.0 – 5.0 Epochs** | $60.0\text{M} - 75.0\text{M}$ | **1.43 – 1.79** | $1.89 \times 10^{16}$ | **Moderate Overfitting Risk.** Excellent convergence on domain loss. Requires monitoring train vs. val loss curves and checkpointing at validation minimum (`checkpoint_best.pt`). |
| **C4: Extended Standard** | **Standard-42M**<br>($L=8, d=512$) | $15.0\text{M}$ tokens | **8.0 Epochs** | $120.0\text{M}$ tokens | **2.86** | $3.02 \times 10^{16}$ | **High Overfitting Risk.** Validation loss expected to plateau around epoch 4–5 and rise thereafter; memorization of specific formula phrasing likely without increased dropout. |
| **C5: Compact Single Pass** | **Compact-25M**<br>($L=6, d=384$) | $15.0\text{M}$ tokens | **1.0 Epoch** | $15.0\text{M}$ tokens | **0.60** | $2.26 \times 10^{15}$ | **Zero Overfitting Risk.** Fast training on constrained hardware, but undertrained representations for complex derivation steps. |
| **C6: Compact Moderate** | **Compact-25M**<br>($L=6, d=384$) | $15.0\text{M}$ tokens | **3.0 – 4.0 Epochs** | $45.0\text{M} - 60.0\text{M}$ | **1.79 – 2.39** | $6.78 \times 10^{15}$ | **Low-to-Moderate Overfitting Risk.** Highly sample-efficient. The 25M model has fewer parameters to memorize tokens, encouraging generalization across epochs. |
| **C7: Compact Tier 1** | **Compact-25M**<br>($L=6, d=384$) | $15.0\text{M}$ tokens | **5.0 – 6.0 Epochs** | $75.0\text{M} - 90.0\text{M}$ | **2.99 – 3.58** | $1.02 \times 10^{16}$ | **Moderate Overfitting Risk.** Reaches near-optimal empirical capacity for 25M parameters while staying well within undergraduate cloud compute allocations. |
| **C8: Expanded Corpus Standard** | **Standard-42M**<br>($L=8, d=512$) | $18.0\text{M}$ tokens<br>*(with D2L / additions)* | **4.0 Epochs** | $72.0\text{M}$ tokens | **1.72** | $1.81 \times 10^{16}$ | **Low-to-Moderate Overfitting Risk.** Higher token diversity reduces multi-epoch memorization pressure while delivering robust domain specialization. |

---

## 5. Summary & Decision Request

We invite faculty instruction on two specific choices:
1. **Source Authorization:** Select **Path A** (Pure Permissive CC-BY-SA/BSD/CC0 at ~15.2M tokens) or **Path B** (Approve D2L under CC-BY-NC-SA 4.0 at ~16.4M tokens).
2. **Compute Operating Point:** Select the target model capacity (**Standard-42M** vs. **Compact-25M**) and training duration (**2–3 epochs** for conservative regularization vs. **4–5 epochs** for maximal domain density).
