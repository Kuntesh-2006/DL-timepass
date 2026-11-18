# License and Attribution Governance Plan

This document establishes the IP, copyright, and licensing compliance protocol for all corpora ingested into the **Domain LLM Education Assistant** project, enforcing strict adherence to **Rule 6** (*Every source needs a recorded license and file hash before entering the corpus*).

---

## 1. Governance Principles & Source Admissibility

1. **Explicit Legal License Required:** No source text, dataset, or textbook excerpt may be ingested if its license is unknown, unspecified, or disputed.
2. **Immutability of Ingested Raw Data:** Every ingested raw file is downloaded or copied into `data/raw/` with read-only permissions and cryptographically signed with a SHA-256 digest in `data/manifests/source_register.csv`.
3. **Traceability:** Every training document retains a pointer (`source_id`) to its register entry.

---

## 2. Ingested Dataset Licenses & Terms Handling

| Source Category | Ingested Dataset / Origin | Primary License | Permitted Project Usage | Special Attribution / Share-Alike Handling |
| :--- | :--- | :--- | :--- | :--- |
| **General Anchor** | **WikiText-103 Raw** | `CC BY-SA 3.0` | Pretraining token anchor ($\ge 30\%$) | **Share-Alike Compliance:** WikiText articles are licensed under Creative Commons Attribution-ShareAlike 3.0. In accordance with open-source legal consensus regarding machine learning training on text corpora, the trained model weights are not considered an automatic adaptation of individual text chunks; however, any extracted processed dataset releases derived from WikiText are distributed under `CC BY-SA 3.0` with full attribution to Wikimedia contributors. |
| **General Anchor** | **FineWeb-Edu Sample** | `ODC-By v1.0` | Pretraining stream (strictly capped) | **Attribution:** Requires attribution notice to HuggingFace / FineWeb-Edu curators. No share-alike restriction. |
| **Evaluation Only** | **SciQ Dataset** | `CC BY-NC 3.0` | Diagnostic inspiration & evaluation | **Strict Isolation:** Non-commercial educational use only. **Zero pretraining ingestion:** Kept sealed in `data/eval/` to prevent benchmark test leakage. |
| **Evaluation Only** | **AI2 ARC Challenge** | `CC BY-SA 4.0` | Reasoning evaluation benchmark | **Strict Isolation:** Retained exclusively in `data/eval/` for post-training reasoning validation. Kept separate from training tokens. |
| **Domain ML Core** | **University ML Course Notes** | `CC BY 4.0` / `CC BY-NC-SA 4.0` | Pretraining & RAG retrieval index ($\ge 50\%$) | Full attribution to course authors and academic instructors recorded in `source_register.csv`. |
| **Code & Math** | **Verified ML Code & Derivations** | `MIT` / `Apache-2.0` | Pretraining syntactic stream ($\le 20\%$) | Standard software license compliance; licenses preserved in manifests. |

---

## 3. Detailed Handling of Share-Alike (CC BY-SA)

### Scope of Share-Alike Obligations
- Creative Commons Share-Alike licenses (`CC BY-SA 3.0` and `CC BY-SA 4.0`) require that any *Adaptation* or *Derivative Work* created from the licensed material must be licensed under the same or compatible terms.
- To maintain legal certainty in this TY BTech Major Project:
  1. **Dataset Derivations:** Any cleaned, tokenized, or filtered text derivatives created from WikiText-103 or Wikipedia excerpts that are publicly published will be licensed under `CC BY-SA 3.0`.
  2. **Model Weights:** The student model weights are trained on an aggregate mixture containing multiple independent sources (WikiText, open textbooks, course notes, code). In our project documentation and model cards, we provide transparent attribution and release all associated project configurations, code, and artifacts under permissive educational and CC BY-SA compatible terms.
  3. **No Unlicensed Scrapes:** Web scrapes lacking clear Creative Commons or open documentation licenses are forbidden from entering `data/raw/`.

---

## 4. Evaluation Benchmark Containment (Anti-Contamination)

To protect the scientific validity of our downstream evaluations:
- **SciQ & AI2 ARC** are strictly classified as `evaluation_isolated`.
- The ingestion pipeline and document splitter verify that all files with `allowed_use: Evaluation` are partitioned directly into `data/eval/`.
- The tokenizer trainer and pretraining dataloaders refuse to load items with `is_eval_only == True`.

---

## 5. Audit & Provenance Verification

- The integrity of all sources is audited via the CLI:
  ```bash
  python -m src.data.ingest verify
  ```
- Any altered file, mismatched cryptographic hash, or missing raw asset triggers an immediate build failure at Gate G1.
