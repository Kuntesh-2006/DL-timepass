"""Pretraining token composition tracker and governance audit.

Rule 1 Enforcement:
Counts tokens as 'actual ingested' ONLY from files that physically exist in data/raw/
with a matching cryptographic SHA-256 hash in source_register.csv.
Declared, planned, or pending figures are strictly isolated in a separate 'planned' column.
"""

import csv
from pathlib import Path
from typing import Any, Dict, List
from src.data.ingest import compute_file_sha256

TARGET_COMPOSITION = {
    "general": {"min_pct": 30.0, "max_pct": 50.0, "target_planned_tokens": 10_000_000, "description": "WikiText-103 raw subsample (10M)"},
    "domain": {"min_pct": 50.0, "max_pct": 70.0, "target_planned_tokens": 15_500_000, "description": "Wikipedia ML categories, scikit-learn, arXiv ML"},
    "code_formula": {"min_pct": 0.0, "max_pct": 20.0, "target_planned_tokens": 4_500_000, "description": "PyTorch & NumPy official tutorials/docs"},
}


def categorize_topic(topic: str, notes: str = "", allowed_use: str = "") -> str:
    """Categorize register source into pretraining composition bins."""
    combined = (topic + " " + notes + " " + allowed_use).lower()

    if "evaluation" in combined or "benchmark" in combined:
        return "evaluation_isolated"

    if "code" in combined or "formula" in combined or "python" in combined or "numpy" in combined or "pytorch" in combined:
        return "code_formula"
    elif "general" in combined or "wikipedia exposition" in combined or "wikitext" in combined:
        return "general"
    else:
        return "domain"


def audit_corpus_composition(
    register_csv: Path = Path("data/manifests/source_register.csv"),
    raw_dir: Path = Path("data/raw"),
) -> Dict[str, Any]:
    """Calculate pretraining token composition distinguishing actual verified tokens from planned figures."""
    register_csv = Path(register_csv)
    raw_dir = Path(raw_dir)

    counts = {
        "general": {"ingested_tokens": 0, "ingested_bytes": 0, "planned_tokens": 0, "sources_ingested": 0, "sources_planned": 0},
        "domain": {"ingested_tokens": 0, "ingested_bytes": 0, "planned_tokens": 0, "sources_ingested": 0, "sources_planned": 0},
        "code_formula": {"ingested_tokens": 0, "ingested_bytes": 0, "planned_tokens": 0, "sources_ingested": 0, "sources_planned": 0},
        "evaluation_isolated": {"ingested_tokens": 0, "planned_tokens": 0, "sources_ingested": 0, "sources_planned": 0},
        "blocked": {"sources": 0},
    }

    if register_csv.exists():
        with open(register_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                source_id = row.get("source_id", "")
                status = row.get("status", "").lower()
                topic = row.get("domain_topic", "")
                notes = row.get("notes", "")
                allowed_use = row.get("allowed_use", "")
                stored_hash = row.get("file_hash", "")
                raw_size = int(row.get("raw_size", 0) or 0)

                if status == "blocked":
                    counts["blocked"]["sources"] += 1
                    continue

                category = categorize_topic(topic, notes, allowed_use)
                if category not in counts:
                    category = "domain"

                # Check if matching file physically exists in data/raw/ with valid hash
                matching_files = list(raw_dir.glob(f"{source_id}_*")) if raw_dir.exists() else []
                is_verified_on_disk = False
                actual_file_size = 0

                if matching_files:
                    target_f = matching_files[0]
                    if target_f.is_file():
                        try:
                            disk_hash = compute_file_sha256(target_f)
                            if disk_hash == stored_hash and stored_hash not in ("PENDING_DOWNLOAD", "NONE_BLOCKED", ""):
                                is_verified_on_disk = True
                                actual_file_size = target_f.stat().st_size
                        except Exception:
                            is_verified_on_disk = False

                # Planned tokens calculation (10M for wikitext-103 subsample or ~4.2 bytes/token)
                if "SRC-GEN-001" in source_id:
                    planned_tok = 10_000_000
                elif raw_size > 0:
                    planned_tok = max(int(raw_size / 4.2), 0)
                else:
                    planned_tok = 0

                if is_verified_on_disk:
                    actual_tok = max(int(actual_file_size / 4.2), 0)
                    counts[category]["ingested_tokens"] += actual_tok
                    counts[category]["ingested_bytes"] += actual_file_size
                    counts[category]["sources_ingested"] += 1
                else:
                    counts[category]["planned_tokens"] += planned_tok
                    counts[category]["sources_planned"] += 1

    total_ingested = (
        counts["general"]["ingested_tokens"]
        + counts["domain"]["ingested_tokens"]
        + counts["code_formula"]["ingested_tokens"]
    )

    total_planned = (
        counts["general"]["planned_tokens"]
        + counts["domain"]["planned_tokens"]
        + counts["code_formula"]["planned_tokens"]
        + total_ingested
    )

    percentages = {"ingested": {}, "planned": {}}
    compliance = {}

    for cat, limits in TARGET_COMPOSITION.items():
        ing_tok = counts[cat]["ingested_tokens"]
        plan_tok = counts[cat]["planned_tokens"] + ing_tok

        ing_pct = round((ing_tok / total_ingested * 100.0), 2) if total_ingested > 0 else 0.0
        plan_pct = round((plan_tok / total_planned * 100.0), 2) if total_planned > 0 else 0.0

        percentages["ingested"][cat] = ing_pct
        percentages["planned"][cat] = plan_pct

        is_ing_compliant = (ing_pct >= limits["min_pct"]) and (ing_pct <= limits["max_pct"])
        compliance[cat] = {
            "ingested_pct": ing_pct,
            "planned_pct": plan_pct,
            "target_min": limits["min_pct"],
            "target_max": limits["max_pct"],
            "status": "PASS" if is_ing_compliant else ("PENDING_INGESTION" if total_ingested == 0 else "OUT_OF_BOUNDS"),
        }

    return {
        "total_ingested_tokens": total_ingested,
        "total_planned_tokens": total_planned,
        "categories": counts,
        "percentages": percentages,
        "compliance": compliance,
    }


def format_composition_report(audit_result: Dict[str, Any]) -> str:
    """Format audit results as a strict Markdown table separating Ingested vs Planned tokens."""
    total_ingested = audit_result["total_ingested_tokens"]
    total_planned = audit_result["total_planned_tokens"]

    lines = [
        "## 📊 Pretraining Token Composition Report (Gate G1)",
        "",
        f"- **Actual Verified Tokens on Disk (`data/raw/`):** `{total_ingested:,}` tokens",
        f"- **Total Target Corpus Capacity (Planned):** `{total_planned:,}` tokens (30.0M Target)",
        "",
        "| Stream Category | Target % | Actual Ingested | Ingested % | Planned / Approved | Planned % | Ingested Status | Description |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    for cat, data in audit_result["compliance"].items():
        desc = TARGET_COMPOSITION[cat]["description"]
        ing_tok = audit_result["categories"][cat]["ingested_tokens"]
        plan_tok = audit_result["categories"][cat]["planned_tokens"] + ing_tok
        target_str = f"≥ {data['target_min']}%" if data['target_min'] > 0 else f"≤ {data['target_max']}%"
        if data['target_min'] > 0 and data['target_max'] < 100:
            target_str = f"{data['target_min']}% – {data['target_max']}%"

        status_tag = data["status"]
        if status_tag == "PASS":
            status_emoji = "✅ PASS"
        elif status_tag == "PENDING_INGESTION":
            status_emoji = "⏳ PENDING INGESTION"
        else:
            status_emoji = "⚠️ OUT OF BOUNDS"

        lines.append(
            f"| **{cat.capitalize()}** | {target_str} | {ing_tok:,} | {data['ingested_pct']:.1f}% | "
            f"{plan_tok:,} | {data['planned_pct']:.1f}% | {status_emoji} | {desc} |"
        )

    isolated_eval = audit_result["categories"]["evaluation_isolated"]["sources_ingested"] + audit_result["categories"]["evaluation_isolated"]["sources_planned"]
    blocked_count = audit_result["categories"].get("blocked", {}).get("sources", 0)

    lines.extend([
        "",
        f"- **Isolated Evaluation Benchmark Sources:** `{isolated_eval}` (SciQ & ARC; held in `data/eval/`)",
        f"- **Blocked Sources:** `{blocked_count}` (D2L & Bishop; excluded from pretraining)",
    ])
    return "\n".join(lines)
