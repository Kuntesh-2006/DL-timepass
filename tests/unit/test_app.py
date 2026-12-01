"""Unit tests for the Streamlit educational application (Phase 12 / Rule 10)."""

import pytest
from src.app.streamlit_app import (
    APP_VERSION,
    DATA_CORPUS_VERSION,
    MAX_CSV_BYTES,
    MODEL_MODE_M2_AGENT,
    MODEL_MODE_STUB,
    MODEL_MODE_TRAINED,
    STUDENT_MODEL_NAME,
    TOKENIZER_VERSION,
    create_agent_planner,
)


def test_app_constants():
    """Verify application version and governance metadata."""
    assert "v12" in APP_VERSION
    assert "corpus-freeze" in DATA_CORPUS_VERSION
    assert MAX_CSV_BYTES == 5 * 1024 * 1024
    assert "42m" in STUDENT_MODEL_NAME.lower()
    assert "bpe_16k" in TOKENIZER_VERSION


def test_app_planner_initialization():
    """Verify ReActPlanner can be instantiated for the app with all tools."""
    from src.agent.router import ToolRouter
    from src.agent.planner import ReActPlanner

    router = ToolRouter(timeout_seconds=5.0, register_defaults=True)
    planner = ReActPlanner(router=router, max_steps=5)

    assert planner.max_steps == 5
    assert "calculate_metric" in router.registry
    assert "retrieve_course_material" in router.registry
    assert "analyse_small_csv" in router.registry
    assert "query_course_db" in router.registry


def test_app_create_agent_planner_modes():
    """Verify Streamlit app connects StudentModelClient in M2 & M2 Agent modes and preserves Stub mode."""
    from src.agent.planner import StudentModelClient, StubModelClient

    agent_planner = create_agent_planner(mode=MODEL_MODE_M2_AGENT)
    assert isinstance(agent_planner.model_client, StudentModelClient)
    assert "checkpoint_m2_agent_best.pt" in str(agent_planner.model_client.checkpoint_path)

    trained_planner = create_agent_planner(mode=MODEL_MODE_TRAINED)
    assert isinstance(trained_planner.model_client, StudentModelClient)
    assert "checkpoint_m2_best.pt" in str(trained_planner.model_client.checkpoint_path)

    stub_planner = create_agent_planner(mode=MODEL_MODE_STUB)
    assert isinstance(stub_planner.model_client, StubModelClient)


def test_app_trained_mode_missing_checkpoint_raises_no_silent_fallback():
    """Verify trained modes raise FileNotFoundError instead of falling back to StubModelClient."""
    with pytest.raises(FileNotFoundError):
        create_agent_planner(
            mode=MODEL_MODE_TRAINED,
            checkpoint_path="artifacts/checkpoints/nonexistent_m2.pt",
        )
    with pytest.raises(FileNotFoundError):
        create_agent_planner(
            mode=MODEL_MODE_M2_AGENT,
            checkpoint_path="artifacts/checkpoints/nonexistent_m2_agent.pt",
        )
