"""Pretraining token composition tracker and governance audit."""

import csv
from pathlib import Path
from typing import Any, Dict, List

TARGET_COMPOSITION = {
    "general": {"min_pct": 30.0, "max_pct": 50.0, "description": "General English & STEM anchor (WikiText, FineWeb-Edu)"},
    "domain": {"min_pct": 50.0, "max_pct": 70.0, "description": "Machine Learning core textbooks, notes, and tutorials"},
    "code_formula": {"min_pct": 0.0, "max_pct": 20.0, "description": "NumPy/PyTorch implementations & LaTeX derivations"},
}


def categorize_topic(topic: str, notes: str = "", allowed_use: str = "") -> str:
    """Categorize register source into pretraining composition bins."""
    combined = (topic + " " + notes + " " + allowed_use).lower()

    # Ignore eval-only benchmarks
    if "evaluation" in combined or "benchmark" in combined:
        return "evaluation_isolated"

    if "code" in combined or "formula" in combined or "python" in combined or "numpy" in combined:
        return "code_formula"
    elif "general" in combined or "wikipedia" in combined or "wikitext" in combined:
        return "general"
    else:
        # Default for ML education topics
        return "domain"


def audit_corpus_composition(
    register_csv: Path = Path("data/manifests/source_register.csv"),
    raw_dir: Path = Path("data/raw"),
) -> Dict[str, Any]:
    """Calculate current pretraining token composition from source register and raw data."""
    register_csv = Path(register_csv)
    raw_dir = Path(raw_dir)

    category_counts = {
        "general": {"sources": 0, "bytes": 0, "estimated_tokens": 0},
        "domain": {"sources": 0, "bytes": 0, "estimated_tokens": 0},
        "code_formula": {"sources": 0, "bytes": 0, "estimated_tokens": 0},
        "evaluation_isolated": {"sources": 0, "bytes": 0, "estimated_tokens": 0},
        "blocked": {"sources": 0, "bytes": 0, "estimated_tokens": 0},
    }

    if register_csv.exists():
        with open(register_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                status = row.get("status", "").lower()
                topic = row.get("domain_topic", "")
                notes = row.get("notes", "")
                allowed_use = row.get("allowed_use", "")

                if status == "blocked":
                    category_counts["blocked"]["sources"] += 1
                    continue

                category = categorize_topic(topic, notes, allowed_use)

                raw_size = int(row.get("raw_size", 0) or 0)
                # If WikiText-103 is planned for 15M token subsampling, use planned subsample size:
                if "SRC-GEN-001" in row.get("source_id", "") and "subsample ~15M" in notes:
                    est_tokens = 15_000_000
                else:
                    # Approximation: ~4.2 bytes per token for educational English text
                    est_tokens = max(int(raw_size / 4.2), 0)

                if category in category_counts:
                    category_counts[category]["sources"] += 1
                    category_counts[category]["bytes"] += raw_size
                    category_counts[category]["estimated_tokens"] += est_tokens

    # Check raw data files on disk for any additional ingested sources
    if raw_dir.exists():
        for f in raw_dir.glob("*"):
            if f.is_file() and not f.name.endswith(".gitkeep"):
                # If size is larger on disk than registered, update
                f_size = f.stat().st_size
                name_lower = f.name.lower()
                if "wikitext" in name_lower:
                    cat = "general"
                elif "code" in name_lower or "exercise" in name_lower:
                    cat = "code_formula"
                else:
                    cat = "domain"
                if category_counts[cat]["bytes"] == 0:
                    category_counts[cat]["bytes"] += f_size
                    category_counts[cat]["estimated_tokens"] += int(f_size / 4.2)

    total_pretrain_tokens = (
        category_counts["general"]["estimated_tokens"]
        + category_counts["domain"]["estimated_tokens"]
        + category_counts["code_formula"]["estimated_tokens"]
    )

    # Calculate percentages
    percentages = {}
    compliance = {}
    for cat, limits in TARGET_COMPOSITION.items():
        if total_pretrain_tokens > 0:
            pct = (category_counts[cat]["estimated_tokens"] / total_pretrain_tokens) * 100.0
        else:
            pct = 0.0
        percentages[cat] = round(pct, 2)

        # Check bounds
        is_compliant = (pct >= limits["min_pct"]) and (pct <= limits["max_pct"])
        compliance[cat] = {
            "current_pct": round(pct, 2),
            "target_min": limits["min_pct"],
            "target_max": limits["max_pct"],
            "status": "PASS" if is_compliant else ("PENDING_DATA" if total_pretrain_tokens == 0 else "FAIL"),
        }

    return {
        "total_pretraining_tokens_est": total_pretrain_tokens,
        "categories": category_counts,
        "percentages": percentages,
        "compliance": compliance,
    }


def format_composition_report(audit_result: Dict[str, Any]) -> str:
    """Format audit results as a clean Markdown table."""
    total_tokens = audit_result["total_pretraining_tokens_est"]
    lines = [
        "## 📊 Pretraining Token Composition Report",
        "",
        f"- **Total Estimated Pretraining Tokens:** `{total_tokens:,}`",
        "",
        "| Stream Category | Target % | Current Estimated Tokens | Current % | Compliance Status | Description |",
        "| :--- | :---: | :---: | :---: | :---: | :--- |",
    ]

    for cat, data in audit_result["compliance"].items():
        desc = TARGET_COMPOSITION[cat]["description"]
        tokens = audit_result["categories"][cat]["estimated_tokens"]
        curr_pct = data["current_pct"]
        target_str = f"≥ {data['target_min']}%" if data['target_min'] > 0 else f"≤ {data['target_max']}%"
        if data['target_min'] > 0 and data['target_max'] < 100:
            target_str = f"{data['target_min']}% – {data['target_max']}%"

        status_emoji = "✅ PASS" if data["status"] == "PASS" else ("⚠️ PENDING INGESTION" if data["status"] == "PENDING_DATA" else "❌ OUT OF BOUNDS")
        lines.append(f"| **{cat.capitalize()}** | {target_str} | {tokens:,} | {curr_pct:.1f}% | {status_emoji} | {desc} |")

    isolated_eval_sources = audit_result["categories"]["evaluation_isolated"]["sources"]
    blocked_sources = audit_result["categories"].get("blocked", {}).get("sources", 0)
    lines.extend([
        "",
        f"- **Isolated Evaluation Benchmark Sources:** `{isolated_eval_sources}` (Sealed from training corpus)",
        f"- **Blocked Sources (Pending Permission / Commercial Copyright):** `{blocked_sources}` (Excluded from pretraining)",
    ])
    return "\n".join(lines)
