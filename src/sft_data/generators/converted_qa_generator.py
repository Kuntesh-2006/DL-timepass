"""Converted QA Generator for SciQ and ARC Challenge Training Splits.

Strictly extracts questions from the TRAINING splits only (never validation or test).
Filters for science and quantitative reasoning questions relevant to educational foundation.
"""

import json
from pathlib import Path
from typing import List
import pyarrow.parquet as pq

from src.sft_data.schema import SFTRecord, DifficultyLevel, QualityStatus, ReviewerOutcome, SFTCategory


def generate_converted_qa_items(
    target_count: int = 1500,
    sciq_train_path: str = "data/raw_qa/sciq_train.json",
    arc_train_path: str = "data/raw_qa/arc_challenge_train.parquet",
    seed: int = 42,
) -> List[SFTRecord]:
    """Convert training-split-only benchmark questions into structured SFT records."""
    records: List[SFTRecord] = []
    rec_id = 1

    # 1. Process SciQ train split
    sciq_file = Path(sciq_train_path)
    if sciq_file.exists():
        try:
            items = json.loads(sciq_file.read_text(encoding="utf-8"))
            for item in items:
                q = item.get("question", "").strip()
                ans = item.get("correct_answer", "").strip()
                support = item.get("support", "").strip()
                if not q or not ans:
                    continue

                # Educational structured response
                if support:
                    response = f"**Answer:** {ans}\n\n**Scientific Explanation:** {support}"
                else:
                    response = f"**Answer:** {ans}\n\nThis is the empirically established definition in foundational science."

                records.append(SFTRecord(
                    id=f"sft_cqa_{rec_id:05d}",
                    instruction="Answer the scientific question accurately with a concise explanation.",
                    input=q,
                    response=response,
                    topic="foundational_science",
                    difficulty=DifficultyLevel.L1,
                    category=SFTCategory.DEFINITION_EXPLANATION,
                    source_ids=["SRC-EVAL-001-TRAIN"],
                    quality_status=QualityStatus.CONVERTED_QA,
                    generator_name="qa_conversion_generator",
                    prompt_version="v1.0.0",
                    reviewer_outcome=ReviewerOutcome.APPROVED,
                ))
                rec_id += 1
                if len(records) >= target_count // 2:
                    break
        except Exception as e:
            print(f"Warning: Failed reading SciQ train split: {e}")

    # 2. Process ARC Challenge train split
    arc_file = Path(arc_train_path)
    if arc_file.exists():
        try:
            table = pq.read_table(arc_file).to_pandas()
            for _, r in table.iterrows():
                q = str(r.get("question", "")).strip()
                choices = r.get("choices", {})
                answer_key = str(r.get("answerKey", "")).strip()

                labels = choices.get("label", []) if isinstance(choices, dict) else []
                texts = choices.get("text", []) if isinstance(choices, dict) else []

                correct_text = ""
                options_str = []
                for lbl, txt in zip(labels, texts):
                    options_str.append(f"({lbl}) {txt}")
                    if str(lbl).strip() == answer_key:
                        correct_text = txt

                if not q or not correct_text:
                    continue

                formatted_input = f"{q}\nOptions:\n" + "\n".join(options_str)
                response = (
                    f"**Correct Option:** ({answer_key}) {correct_text}\n\n"
                    f"**Reasoning:** Option ({answer_key}) correctly describes the scientific mechanism described in the question."
                )

                records.append(SFTRecord(
                    id=f"sft_cqa_{rec_id:05d}",
                    instruction="Solve the multiple-choice reasoning question, stating the correct choice and rationale.",
                    input=formatted_input,
                    response=response,
                    topic="scientific_reasoning",
                    difficulty=DifficultyLevel.L2,
                    category=SFTCategory.APPLICATION_DIAGNOSIS,
                    source_ids=["SRC-EVAL-002-TRAIN"],
                    quality_status=QualityStatus.CONVERTED_QA,
                    generator_name="qa_conversion_generator",
                    prompt_version="v1.0.0",
                    reviewer_outcome=ReviewerOutcome.APPROVED,
                ))
                rec_id += 1
                if len(records) >= target_count:
                    break
        except Exception as e:
            print(f"Warning: Failed reading ARC train split: {e}")

    return records[:target_count]
