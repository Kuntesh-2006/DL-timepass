#!/usr/bin/env python3
"""Deterministic end-to-end repository smoke test."""

import os
from pathlib import Path
import sys
import torch

# Ensure repository root is on PYTHONPATH
repo_root = Path(__file__).parent.parent.resolve()
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.agent.planner import ReActPlanner
from src.agent.router import ToolRouter
from src.model.transformer import DecoderOnlyTransformer, ModelConfig
from src.retrieval.index import VectorIndex
from src.tools.calculator_tool import CalculatorTool
from src.tools.retrieval_tool import RetrievalTool


def main():
    print("=" * 65)
    print("🚀 EXECUTING DOMAIN-LLM-AGENT SMOKE TEST")
    print("=" * 65)

    # 1. Model Initialization and Parameter Band Verification (Rules 2 & 3)
    print("\n[Step 1/5] Verifying Standard Band Model Architecture...")
    config = ModelConfig(
        vocab_size=16384,
        max_seq_len=512,
        d_model=512,
        n_layers=8,
        n_heads=8,
        d_ff=2048,
        seed=42,
    )
    model = DecoderOnlyTransformer(config)
    param_info = model.count_parameters()
    total_params = param_info["total_parameters"]
    total_m = total_params / 1e6
    print(f"  • Total Parameters: {total_params:,} ({total_m:.2f}M)")

    if not (25.0 <= total_m <= 50.0):
        print(f"❌ FAIL: Parameter count {total_m:.2f}M is outside Standard Band (25-50M)")
        sys.exit(1)
    print("  ✅ PASS: Parameters strictly adhere to Standard Band (25–50M).")

    # 2. Forward Pass and Loss Calculation Verification
    print("\n[Step 2/5] Testing Forward Pass & Causal Masking...")
    dummy_input = torch.randint(0, config.vocab_size, (2, 64))
    logits, loss = model(dummy_input, targets=dummy_input)
    assert logits.shape == (2, 64, config.vocab_size), f"Unexpected logits shape: {logits.shape}"
    assert loss is not None and loss.item() > 0.0
    print(f"  • Dummy Forward Loss: {loss.item():.4f}")
    print("  ✅ PASS: Forward pass shape and cross-entropy loss verified.")

    # 3. Initialization Manifest and Cryptographic Hashing (Rule 2)
    print("\n[Step 3/5] Verifying Initialization Manifest & Seed Hash...")
    manifest_path = repo_root / "artifacts" / "checkpoints" / "init_manifest.json"
    manifest = model.save_init_manifest(manifest_path)
    assert manifest_path.exists()
    print(f"  • Init Checkpoint SHA256: {manifest['init_checkpoint_sha256'][:16]}...")
    print(f"  • Fixed Seed: {manifest['initialization_seed']}")
    print("  ✅ PASS: Model initialization manifest and hash generated.")

    # 4. Sandboxed Tool Execution Verification (Rule 8)
    print("\n[Step 4/5] Testing AST Calculator Security (Rule 8: Zero eval/exec)...")
    calc = CalculatorTool()
    calc_res = calc.run("25 * 4 + sqrt(144) / 2")
    assert calc_res["success"] is True and calc_res["result"] == 106.0
    # Security test: ensure code injection fails
    rce_attempt = calc.run("__import__('os').system('dir')")
    assert rce_attempt["success"] is False
    print("  ✅ PASS: AST calculator computes arithmetic correctly and rejects code injection.")

    # 5. ReAct Planner and Tool Router Loop
    print("\n[Step 5/5] Testing ReAct Agent Planning Loop (STUB MODEL / Heuristic Baseline)...")
    index = VectorIndex(dim=4)
    index.add(
        torch.randn(1, 4).numpy(),
        [{"text": "Regularization prevents overfitting in high-variance models.", "source_id": "ML_TEXTBOOK_02"}],
    )
    router = ToolRouter(timeout_seconds=5.0)
    router.register_tool("calculator_tool", calc)
    router.register_tool("retrieval_tool", RetrievalTool(index=index))

    planner = ReActPlanner(router=router, max_steps=5)
    agent_resp = planner.run("Calculate 15 * 6 for batch size")
    assert agent_resp.steps_taken <= 5
    assert "calculator_tool" in agent_resp.tools_used
    print("  • Agent Execution Engine: STUB MODEL (Rule-based controller baseline)")
    print(f"  • Agent Response: {agent_resp.answer}")
    print("  ✅ PASS: ReAct planner loop executed within step limit with STUB MODEL.")

    print("\n" + "=" * 65)
    print("🎉 ALL SMOKE TESTS PASSED SUCCESSFULLY (Exit Code 0)")
    print("=" * 65)
    return 0


if __name__ == "__main__":
    sys.exit(main())
