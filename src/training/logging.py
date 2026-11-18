"""Metric logging with strict anti-fabrication tagging (Rule 5).

Rule 5: Never fabricate metrics, logs or results. If something has not been run,
say so. Label every number as pilot, synthetic or final.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, Literal

MetricTag = Literal["pilot", "synthetic", "final", "unrun"]


class MetricLogger:
    """Audit-compliant metric logger enforcing metric provenance tagging."""

    def __init__(self, log_path: Path):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.entries = []

    def log(
        self,
        metric_name: str,
        value: Any,
        tag: MetricTag,
        notes: str = "",
        step: int = 0,
    ) -> Dict[str, Any]:
        """Log a metric with required classification tag."""
        if tag not in ("pilot", "synthetic", "final", "unrun"):
            raise ValueError(f"Invalid tag '{tag}'. Must be pilot, synthetic, final, or unrun.")

        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "step": step,
            "metric": metric_name,
            "value": value,
            "tag": tag,
            "notes": notes,
        }
        self.entries.append(entry)

        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

        return entry
