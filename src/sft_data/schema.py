"""SFT Instruction Record Schema (Gate G3 Compliant).

Enforces strict record structure, field validation, and metadata for both
synthetic and human-reviewed instruction-tuning datasets.
"""

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


class DifficultyLevel(str, Enum):
    L1 = "L1"  # Introductory, definitional, factual recall
    L2 = "L2"  # Intermediate, application, diagnostic reasoning
    L3 = "L3"  # Advanced, mathematical derivation, multi-step agent planning


class QualityStatus(str, Enum):
    FACULTY_VERIFIED = "faculty_verified"
    SYNTHETIC_VALIDATED = "synthetic_validated"
    CONVERTED_QA = "converted_qa"


class ReviewerOutcome(str, Enum):
    APPROVED = "approved"
    PENDING_REVIEW = "pending_review"
    FACULTY_REVIEWED = "faculty_reviewed"
    REJECTED = "rejected"


class SFTCategory(str, Enum):
    DEFINITION_EXPLANATION = "definition_explanation"
    COMPARISON = "comparison"
    APPLICATION_DIAGNOSIS = "application_diagnosis"
    CALCULATION = "calculation"
    GROUNDED_QA = "grounded_qa"
    REFUSAL_INSUFFICIENCY = "refusal_insufficiency"
    TOOL_AGENT_TRACES = "tool_agent_traces"


class SFTRecord(BaseModel):
    """Canonical SFT Instruction Record Schema for Domain LLM."""

    id: str = Field(..., description="Unique record identifier, e.g. ml_sft_00001")
    system: str = Field(
        default="You are an undergraduate machine learning tutor. Provide clear, accurate, and syllabus-aligned explanations.",
        description="System prompt defining persona and behavioral constraints",
    )
    instruction: str = Field(..., min_length=5, description="Primary user prompt or instruction")
    input: str = Field(default="", description="Optional context, tabular schema, or code snippet")
    response: str = Field(..., min_length=10, description="Target gold assistant response")
    topic: str = Field(..., description="Curriculum ML topic, e.g. supervised_learning, optimization")
    difficulty: DifficultyLevel = Field(..., description="Cognitive difficulty level (L1, L2, L3)")
    category: SFTCategory = Field(..., description="One of the seven mandated SFT curriculum categories")
    source_ids: List[str] = Field(default_factory=list, description="Associated source corpus IDs")
    quality_status: QualityStatus = Field(
        default=QualityStatus.SYNTHETIC_VALIDATED, description="Verification status"
    )
    split: str = Field(default="train", description="Dataset split: 'train' or 'val'")
    generator_name: str = Field(
        default="templated_generator", description="Name of generator engine or script"
    )
    prompt_version: str = Field(default="v1.0.0", description="Version of prompt/template used")
    reviewer_outcome: ReviewerOutcome = Field(
        default=ReviewerOutcome.APPROVED, description="Human/faculty reviewer assessment"
    )

    @field_validator("split")
    @classmethod
    def validate_split(cls, v: str) -> str:
        if v not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {v}")
        return v
