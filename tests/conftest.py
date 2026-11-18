"""Pytest configuration and fixture definitions."""

import sys
from pathlib import Path
import pytest

# Add domain-llm-agent to sys.path so 'src' is importable
repo_root = Path(__file__).parent.parent.resolve()
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))


@pytest.fixture
def sample_ml_text():
    return (
        "Linear regression models the relationship between dependent variable y and independent variable x. "
        "The objective is to minimize the sum of squared residuals using gradient descent."
    )


@pytest.fixture
def sample_documents():
    return [
        {"id": "doc1", "text": "Supervised learning algorithms map inputs to labeled target outputs."},
        {"id": "doc2", "text": "Unsupervised learning discovers latent patterns without ground truth targets."},
        {"id": "doc3", "text": "Reinforcement learning optimizes cumulative reward through trial and error."},
        {"id": "doc4", "text": "Cross-validation splits dataset into training and validation folds."},
    ]
