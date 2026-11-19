# License and Attribution Governance Plan

This document establishes the IP, copyright, and licensing compliance protocol for all corpora ingested into the **Domain LLM Education Assistant** project, enforcing strict adherence to **Rule 6** (*Every source needs a recorded license and file hash before entering the corpus*).

---

## 1. Governance Principles & Source Admissibility

1. **Explicit Legal License Required:** No source text, dataset, or documentation excerpt may be ingested if its license is unknown, unspecified, or disputed.
2. **Immutability of Ingested Raw Data:** Every ingested raw file is downloaded or copied into `data/raw/` with read-only permissions and cryptographically signed with a SHA-256 digest in `data/manifests/source_register.csv`.
3. **Traceability:** Every training document retains a pointer (`source_id`) to its register entry.

---

## 2. Ingested Dataset Licenses & Terms Handling

| Source Category | Ingested Dataset / Origin | Primary License | Permitted Project Usage | Special Attribution / Share-Alike Handling |
| :--- | :--- | :--- | :--- | :--- |
| **General Anchor** | **WikiText-103 Raw (`SRC-GEN-001`)** | `CC BY-SA 3.0` | Pretraining token anchor ($\approx 40\%$) | **Legacy Wikimedia Corpus:** Captured by Salesforce Research under `CC BY-SA 3.0`. Retains Wikimedia contributor attribution. |
| **Domain ML Core** | **Wikipedia Technical Categories (`SRC-DOM-002`)** | `CC BY-SA 4.0` | Pretraining domain core ($\ge 50\%$) | **Current Wikimedia Corpus:** Dual-licensed under `CC BY-SA 4.0` and `GFDL`. Dual attribution requirements preserved. |
| **Domain ML Core** | **Scikit-Learn Documentation (`SRC-DOM-003`)** | `BSD-3-Clause` | Pretraining domain core | **Permissive Software License:** Requires copyright notice retention; fully compatible with downstream release. |
| **Domain ML Core** | **arXiv cs.LG / stat.ML Abstracts (`SRC-DOM-004`)** | `CC0-1.0` | Pretraining domain core (capped $\le 25\%$ of domain) | **Public Domain Dedication:** Verified from official page [https://info.arxiv.org/help/api/tou.html](https://info.arxiv.org/help/api/tou.html) (Access Date: 2026-11-19). Quoted: *"You are free to use descriptive metadata1 about arXiv e-prints under the terms of the Creative Commons Universal (CC0 1.0) Public Domain Declaration."* |
| **Domain ML Core** | **Wikibooks Curated Modules (`SRC-DOM-005`)** | `CC BY-SA 4.0` | Pretraining domain core (Linear Algebra, Statistics, Neural Networks) | **Verified Wikimedia License:** Verified from official page [https://en.wikibooks.org/wiki/Wikibooks:Copyrights](https://en.wikibooks.org/wiki/Wikibooks:Copyrights) (Access Date: 2026-11-19). Quoted: *"Permission is granted to copy, distribute and/or modify Wikibooks' text under the terms of the Creative Commons Attribution-ShareAlike 4.0 International License and, unless otherwise noted, the GNU Free Documentation License, unversioned, with no invariant sections, front-cover texts, or back-cover texts."* |
| **Domain ML Core** | **Wikipedia Additional Technical Categories (`SRC-DOM-006`)** | `CC BY-SA 4.0` | Pretraining domain core | **Wikimedia Corpus:** Dual-licensed under `CC BY-SA 4.0` and `GFDL`. Dual attribution requirements preserved. |
| **Code & Formula** | **PyTorch & NumPy Documentation (`SRC-COD-001`)** | `BSD-3-Clause` | Pretraining code stream ($\le 20\%$) | Standard software license compliance; BSD-3-Clause notices preserved. |
| **Code & Formula** | **Scikit-Learn Pedagogical Examples (`SRC-COD-002`)** | `BSD-3-Clause` | Pretraining code stream | **Permissive BSD License:** Verified from official page [https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/COPYING](https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/COPYING) (Access Date: 2026-11-19). Quoted: *"Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met: * Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer."* |
| **Code & Formula** | **Python Documentation & Tutorials (`SRC-COD-003`)** | `PSF-2.0 / 0BSD` | Pretraining code stream | **Python Software Foundation License & Zero-Clause BSD:** Verified from official page [https://docs.python.org/3/license.html](https://docs.python.org/3/license.html) (Access Date: 2026-11-19). Quoted: *"Python software and documentation are licensed under the Python Software Foundation License Version 2."* Code examples dual-licensed: *"Starting with Python 3.8.6, examples, recipes, and other code in the documentation are dual licensed under the PSF License Version 2 and the Zero-Clause BSD license."* Corrected: documentation is governed by PSF-2.0 / 0BSD, not CC BY 4.0. |
| **Code & Formula** | **NumPy User Guide & Fundamentals (`SRC-COD-004`)** | `BSD-3-Clause` | Pretraining code stream | **Permissive BSD License:** Verified from official page [https://numpy.org/doc/stable/license.html](https://numpy.org/doc/stable/license.html) (Access Date: 2026-11-19). Quoted: *"Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met: * Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer."* |
| **Evaluation Only** | **SciQ Benchmark (`SRC-EVAL-001`)** | `CC BY-NC 3.0` | Diagnostic inspiration & evaluation | **Strict Isolation:** Non-commercial educational use only. **Zero pretraining ingestion:** Kept sealed in `data/eval/sciq/`. |
| **Evaluation Only** | **AI2 ARC Challenge (`SRC-EVAL-002`)** | `CC BY-SA 4.0` | Reasoning evaluation benchmark | **Strict Isolation:** Retained exclusively in `data/eval/arc/` for post-training reasoning validation. Kept separate from training tokens. |

---

## 3. Share-Alike Version Variance & The Open Question for Faculty

### License Version Distinction: CC BY-SA 3.0 vs. CC BY-SA 4.0
- **`WikiText-103` (`CC BY-SA 3.0`):** Salesforce Research extracted WikiText-103 from English Wikipedia in 2016 under the `CC BY-SA 3.0` terms then in effect.
- **`Wikipedia Articles` (`CC BY-SA 4.0`):** The Wikimedia Foundation formally transitioned to `CC BY-SA 4.0` in June 2017. All newly crawled Wikipedia category extracts are governed by `CC BY-SA 4.0`.
- **Interoperability:** While Creative Commons permits `CC BY-SA 4.0` derivatives to incorporate `CC BY-SA 3.0` components under one-way compatibility provisions, combining both requires explicit institutional clarity upon publication.

### Open Questions for Faculty Determination
1. **Aggregated Training Corpus Release:**
   If the student team publishes the cleaned, deduplicated, and tokenized training dataset as an open academic artifact, does the faculty mandate releasing the composite corpus under **`CC BY-SA 4.0`** (leveraging upward compatibility) or maintaining a segmented dual-manifest release distinguishing the 3.0 and 4.0 components?
2. **Model Parameter Weights Classification:**
   Does the course faculty and academic institution interpret trained neural network weights as an **Adaptation / Derivative Work** of the pretraining text under Creative Commons jurisprudence?
   - *Option A:* If interpreted as a derivative, the final student model checkpoint must be distributed under **`CC BY-SA 4.0`**.
   - *Option B:* If interpreted as an independent functional mathematical artifact (the predominant open-weights standard: LLaMA, Mistral, OLMo), the model parameters may be distributed under a standard permissive research license (e.g. Apache-2.0 or MIT) with full source attribution.

---

## 4. Evaluation Benchmark Containment (Anti-Contamination)

To protect the scientific validity of downstream evaluations:
- **SciQ & AI2 ARC** are strictly classified as `evaluation_isolated`.
- The ingestion pipeline and document splitter verify that all files with `allowed_use: Evaluation` are partitioned directly into `data/eval/`.
- The tokenizer trainer and pretraining dataloaders refuse to load items with `is_eval_only == True`.

---

## 5. Audit & Provenance Verification

The integrity of all sources is audited via the CLI:
```bash
python -m src.data.ingest verify
```
Any altered file, mismatched cryptographic hash, or missing raw asset triggers an immediate build failure at Gate G1.
