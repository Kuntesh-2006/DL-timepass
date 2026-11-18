"""Read-only CSV metadata inspection tool (Rule 8)."""

from pathlib import Path
from typing import Any, Dict
import pandas as pd


class CSVInspectorTool:
    """Read-only tool for inspecting dataset shapes, column names, and sample head."""

    def __init__(self, allowed_directory: Path = Path("data/raw")):
        self.allowed_directory = Path(allowed_directory).resolve()

    def run(self, relative_path: str, max_rows: int = 5) -> Dict[str, Any]:
        """Inspect a CSV file in a safe, read-only manner."""
        target_path = (self.allowed_directory / relative_path).resolve()

        # Prevent path traversal attacks
        if not str(target_path).startswith(str(self.allowed_directory)):
            return {"success": False, "error": "Access denied: Path traversal outside allowed directory"}

        if not target_path.exists() or not target_path.is_file():
            return {"success": False, "error": f"File not found: {relative_path}"}

        try:
            df = pd.read_csv(target_path, nrows=max_rows)
            # Read metadata without loading entire giant file
            full_df = pd.read_csv(target_path, nrows=1000)
            return {
                "success": True,
                "columns": list(df.columns),
                "sample_rows": df.to_dict(orient="records"),
                "estimated_rows": len(full_df),
                "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
