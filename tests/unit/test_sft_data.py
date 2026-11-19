"""Unit tests for Phase 7 SFT dataset generation, schema validation, and loss masking."""

import json
from pathlib import Path
import pytest
import torch
from tokenizers import Tokenizer

from src.sft_data.schema import SFTRecord, DifficultyLevel, QualityStatus, SFTCategory
from src.sft_data.validators import (
    validate_record,
    validate_schema,
    validate_arithmetic,
    validate_grounded_citation,
    validate_agent_trace,
    validate_no_pii,
)
from src.training.sft_dataset import SFTChatDataset


def test_sft_record_schema_valid():
    """Verify that a compliant record initializes properly and passes schema checks."""
    rec = SFTRecord(
        id="SFT-TEST-0001",
        system="You are an expert AI teaching assistant.",
        instruction="Define gradient descent in optimization.",
        input="",
        response="Gradient descent is an optimization algorithm used to minimize a loss function.",
        topic="optimization",
        category=SFTCategory.DEFINITION_EXPLANATION,
        difficulty=DifficultyLevel.L1,
        source_ids=["SRC-DOM-001"],
        quality_status=QualityStatus.SYNTHETIC_VALIDATED,
        split="train",
        generator_name="synthetic_teacher",
        prompt_version="v1.0",
        reviewer_outcome="approved",
    )
    assert rec.id == "SFT-TEST-0001"
    assert rec.difficulty == DifficultyLevel.L1
    assert rec.quality_status == QualityStatus.SYNTHETIC_VALIDATED
    is_valid, msg = validate_record(rec)
    assert is_valid, f"Validation failed: {msg}"


def test_sft_record_schema_missing_field():
    """Verify that missing mandatory fields are caught."""
    with pytest.raises(Exception):
        SFTRecord(
            id="SFT-ERR-0001",
            instruction="Explain overfitting.",
            # Missing system, response, topic, difficulty, etc.
        )


def test_grounded_citation_validator():
    """Verify grounded QA requires [Source: ...] citations."""
    valid_rec = SFTRecord(
        id="SFT-TEST-CITE-001",
        system="You are a grounded QA assistant.",
        instruction="What causes overfitting?",
        input="Overfitting occurs when a statistical model memorizes the training data.",
        response="Overfitting happens when training data is memorized rather than generalized. [Source: SRC-DOM-001 - Deep Learning]",
        topic="regularization",
        category=SFTCategory.GROUNDED_QA,
        difficulty=DifficultyLevel.L2,
        source_ids=["SRC-DOM-001"],
        quality_status=QualityStatus.SYNTHETIC_VALIDATED,
        split="train",
        generator_name="grounded_qa_generator",
    )
    is_valid, _ = validate_grounded_citation(valid_rec)
    assert is_valid

    invalid_rec = valid_rec.model_copy(update={"response": "Overfitting happens without citation."})
    is_valid, msg = validate_grounded_citation(invalid_rec)
    assert not is_valid
    assert "missing explicit [Source:" in msg


def test_agent_tool_action_validator():
    """Verify agent action traces parse valid JSON and only use allowlisted tools."""
    valid_rec = SFTRecord(
        id="SFT-TEST-AGENT-001",
        system="You are a helpful assistant.",
        instruction="Compute precision.",
        input="",
        response="""Thought: Need to compute 2 + 2.
Action: {"tool": "calculator_tool", "parameters": {"expression": "2 + 2"}}
Observation: 4
Final Answer: 4""",
        topic="agent_traces",
        category=SFTCategory.TOOL_AGENT_TRACES,
        difficulty=DifficultyLevel.L2,
        source_ids=["SRC-COD-001"],
        quality_status=QualityStatus.SYNTHETIC_VALIDATED,
        split="train",
        generator_name="agent_trace_generator",
    )
    is_valid, _ = validate_agent_trace(valid_rec)
    assert is_valid

    # Disallowed tool
    disallowed_rec = valid_rec.model_copy(
        update={"response": """Thought: Let's execute bash.
Action: {"tool": "bash_shell_executor", "parameters": {"cmd": "rm -rf /"}}
Observation: Done
Final Answer: Deleted"""}
    )
    is_valid, msg = validate_agent_trace(disallowed_rec)
    assert not is_valid
    assert "missing allowlisted tool name" in msg


def test_arithmetic_computation_validator():
    """Verify arithmetic validator checks step-by-step calculations and math bolding."""
    valid_rec = SFTRecord(
        id="SFT-TEST-CALC-001",
        system="You are an AI math tutor.",
        instruction="Calculate 5 * 10.",
        input="",
        response="Step 1: Compute product. $5 \\times 10 = 50$. Final Answer: **50**.",
        topic="linear_algebra",
        category=SFTCategory.CALCULATION,
        difficulty=DifficultyLevel.L1,
        source_ids=["SRC-DOM-001"],
        quality_status=QualityStatus.SYNTHETIC_VALIDATED,
        split="train",
        generator_name="calculation_generator",
    )
    is_valid, _ = validate_arithmetic(valid_rec)
    assert is_valid

    no_step_rec = valid_rec.model_copy(update={"response": "The answer is **50**."})
    is_valid, msg = validate_arithmetic(no_step_rec)
    assert not is_valid
    assert "missing step-by-step breakdown" in msg


def test_pii_validator():
    """Verify that records containing emails, phone numbers, or SSNs are rejected."""
    clean_rec = SFTRecord(
        id="SFT-TEST-PII-001",
        system="You are a tutor.",
        instruction="Explain variance.",
        input="",
        response="Variance measures the spread of data points from the mean.",
        topic="statistics",
        category=SFTCategory.DEFINITION_EXPLANATION,
        difficulty=DifficultyLevel.L1,
        source_ids=["SRC-DOM-001"],
        quality_status=QualityStatus.SYNTHETIC_VALIDATED,
        split="train",
        generator_name="synthetic_teacher",
    )
    is_valid, _ = validate_no_pii(clean_rec)
    assert is_valid

    pii_rec = clean_rec.model_copy(update={"response": "Contact prof at teacher@university.edu for help."})
    is_valid, msg = validate_no_pii(pii_rec)
    assert not is_valid
    assert "email" in msg


def test_sft_chat_loss_masking(tmp_path):
    """Verify that prompt tokens and padding receive label -100, while assistant tokens are unmasked."""
    tok_path = Path("artifacts/tokenizer/bpe_16k/tokenizer.json")
    if not tok_path.exists():
        pytest.skip("Tokenizer not found on disk")

    tokenizer = Tokenizer.from_file(str(tok_path))

    test_jsonl = tmp_path / "test_sft.jsonl"
    record = {
        "id": "SFT-TEST-MASK-001",
        "system": "You are a helpful AI.",
        "instruction": "What is 2+2?",
        "input": "",
        "response": "4.",
        "topic": "calculation",
        "category": "calculation",
        "difficulty": "L1",
        "source_ids": ["SRC-DOM-001"],
        "quality_status": "reviewed_accepted",
        "split": "train",
    }
    with open(test_jsonl, "w", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    dataset = SFTChatDataset(str(test_jsonl), tokenizer, max_seq_len=64)
    item = dataset[0]

    input_ids = item["input_ids"]
    labels = item["labels"]

    assert input_ids.shape == labels.shape
    assert input_ids.shape[0] == 64

    num_masked = (labels == -100).sum().item()
    num_unmasked = (labels != -100).sum().item()

    assert num_masked > 0, "Prompt and padding must be masked (-100)"
    assert num_unmasked > 0, "Assistant response tokens must have valid labels"

    unmasked_indices = (labels != -100).nonzero(as_tuple=True)[0]
    assert torch.equal(labels[unmasked_indices], input_ids[unmasked_indices]), "Unmasked label tokens must match input_ids"
