import re
from pathlib import Path

scripts = [
    'scripts/colab_runner.py',
    'scripts/evaluate_models_comparison.py',
    'scripts/faculty_demo.py',
    'scripts/rigorous_model_comparison.py',
    'scripts/run_training_resume_test.py',
    'scripts/run_training_smoke.py',
    'scripts/verify_app_e2e.py',
    'src/agent/planner.py',
    'src/app/streamlit_app.py',
    'src/eval/runner.py',
    'src/eval/systems.py',
    'src/mlops/lookup.py',
    'src/model/generation.py',
    'src/training/checkpoint.py',
    'src/training/evaluate_sft.py',
    'src/training/pretrain.py',
    'src/training/sft.py',
    'tests/unit/test_mlops.py',
    'tests/unit/test_model.py',
    'tests/unit/test_phase10_agent.py',
    'tests/unit/test_training.py'
]

print("=== CHECKPOINT LOADING INVENTORY ===")
for s in scripts:
    p = Path(s)
    if not p.exists():
        continue
    with open(p, "r", encoding="utf-8") as f:
        content = f.read()
    ckpts = re.findall(r'["\']([^"\']*(?:checkpoint|model)[^"\']*\.pt)["\']', content)
    unique_ckpts = sorted(set(ckpts))
    print(f"{s}:")
    for c in unique_ckpts:
        print(f"   -> {c}")
