"""Tool: analyse_small_csv (Phase 9 / Rule 8).

Executes a fixed allowlist of descriptive analytical operations on small tabular datasets:
- shape, columns, dtypes, describe
- missing_values, value_counts, correlation, group_mean
Enforces:
1. Approved functions only (strict Pydantic literal enum)
2. File-size ceiling (max 5 MB) and row limit (max 5,000 rows)
3. Timeout execution sandbox (5.0s max runtime)
4. Path traversal containment (denies unauthorized filesystem escapes)
5. Zero network access and zero code execution
"""

import concurrent.futures
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_ROW_LIMIT = 5000
EXECUTION_TIMEOUT_SEC = 5.0

ALLOWED_OPERATIONS = Literal[
    "shape",
    "columns",
    "dtypes",
    "describe",
    "missing_values",
    "value_counts",
    "correlation",
    "group_mean",
]


class AnalyseCSVInput(BaseModel):
    """Pydantic JSON Schema for analyse_small_csv tool."""

    file_path: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Relative or workspace path to the CSV file.",
    )
    operation: ALLOWED_OPERATIONS = Field(
        ...,
        description="Approved descriptive operation to execute.",
    )
    column: Optional[str] = Field(
        default=None,
        description="Target column name for value_counts or describe.",
    )
    group_by: Optional[str] = Field(
        default=None,
        description="Categorical column to group by (for group_mean).",
    )
    target_column: Optional[str] = Field(
        default=None,
        description="Numerical column to average per group (for group_mean).",
    )
    max_rows: int = Field(
        default=5000,
        ge=1,
        le=MAX_ROW_LIMIT,
        description=f"Maximum rows to inspect (up to {MAX_ROW_LIMIT}).",
    )


class AnalyseSmallCSVTool:
    """Allowlisted read-only CSV analytical inspection tool."""

    APPROVED_SUBDIRS = ("artifacts", "data", "reports")

    def __init__(
        self,
        allowed_root: Optional[Path] = None,
        approved_dirs: Optional[List[Path]] = None,
    ):
        repo_root = Path(__file__).resolve().parent.parent.parent
        self.allowed_root = (allowed_root or repo_root).resolve()
        if approved_dirs is not None:
            self.approved_dirs = [Path(d).resolve() for d in approved_dirs]
        elif allowed_root is not None:
            # When a custom allowed_root is injected (e.g. unit test tmp_path), allow it directly
            self.approved_dirs = [self.allowed_root]
        else:
            self.approved_dirs = [(self.allowed_root / sub).resolve() for sub in self.APPROVED_SUBDIRS]

    def _resolve_and_validate_path(self, raw_path: str) -> Path:
        if not raw_path or "\x00" in raw_path:
            raise ValueError("Invalid empty or malformed file path.")

        raw_p = Path(raw_path)
        candidate = (self.allowed_root / raw_p) if not raw_p.is_absolute() else raw_p
        p = candidate.resolve()

        # 1. Check workspace root containment (catches .. traversal and external symlinks)
        try:
            rel = p.relative_to(self.allowed_root)
        except ValueError:
            raise PermissionError(f"Access denied: path '{raw_path}' escapes allowed workspace root.")

        # 2. Reject hidden files and directories (e.g., .git/, .env, .venv/)
        if any(part.startswith(".") for part in rel.parts) or any(
            part.startswith(".") for part in raw_p.parts if part not in (".", "..")
        ):
            raise PermissionError(f"Access denied: hidden or protected path '{raw_path}' is not permitted.")

        # 3. Require .csv extension strictly
        if p.suffix.lower() != ".csv":
            raise PermissionError(f"Access denied: only '.csv' files are permitted, got '{p.name}'.")

        # 4. Require canonical path to reside inside an explicitly approved CSV directory
        if not any(self._is_within(p, d) for d in self.approved_dirs):
            raise PermissionError(
                f"Access denied: path '{raw_path}' is outside approved CSV directories."
            )

        if not p.exists():
            raise FileNotFoundError(f"File not found: '{raw_path}'")
        if not p.is_file():
            raise ValueError(f"Path is not a regular file: '{raw_path}'")

        file_size = p.stat().st_size
        if file_size > MAX_FILE_BYTES:
            raise ValueError(
                f"File size {file_size / (1024*1024):.2f} MB exceeds max limit of {MAX_FILE_BYTES / (1024*1024):.1f} MB."
            )

        return p

    @staticmethod
    def _is_within(path: Path, directory: Path) -> bool:
        try:
            path.relative_to(directory)
            return True
        except ValueError:
            return False

    def _execute_operation(self, df: pd.DataFrame, validated: AnalyseCSVInput) -> Dict[str, Any]:
        op = validated.operation

        if op == "shape":
            return {"rows": int(df.shape[0]), "columns": int(df.shape[1])}

        if op == "columns":
            return {"columns": list(df.columns)}

        if op == "dtypes":
            return {"dtypes": {str(c): str(t) for c, t in df.dtypes.items()}}

        if op == "describe":
            if validated.column:
                if validated.column not in df.columns:
                    raise KeyError(f"Column '{validated.column}' not in CSV. Available: {list(df.columns)}")
                desc = df[validated.column].describe().to_dict()
                return {"column": validated.column, "stats": {k: float(v) for k, v in desc.items()}}
            desc_df = df.describe()
            return {"stats": {c: {k: float(v) for k, v in desc_df[c].items()} for c in desc_df.columns}}

        if op == "missing_values":
            missing = df.isnull().sum().to_dict()
            total_rows = len(df)
            return {
                "missing_counts": {str(k): int(v) for k, v in missing.items()},
                "missing_pct": {
                    str(k): round(float(v) / max(total_rows, 1) * 100.0, 2) for k, v in missing.items()
                },
            }

        if op == "value_counts":
            if not validated.column:
                raise ValueError("Operation 'value_counts' requires parameter 'column'.")
            if validated.column not in df.columns:
                raise KeyError(f"Column '{validated.column}' not found. Available: {list(df.columns)}")
            counts = df[validated.column].value_counts().head(25).to_dict()
            return {
                "column": validated.column,
                "counts": {str(k): int(v) for k, v in counts.items()},
                "unique_values_total": int(df[validated.column].nunique()),
            }

        if op == "correlation":
            numeric_df = df.select_dtypes(include=["number"])
            if numeric_df.shape[1] < 2:
                raise ValueError("CSV has fewer than 2 numeric columns for correlation matrix.")
            corr = numeric_df.corr().round(4).to_dict()
            return {"correlation_matrix": corr, "numeric_columns": list(numeric_df.columns)}

        if op == "group_mean":
            if not validated.group_by or not validated.target_column:
                raise ValueError("Operation 'group_mean' requires both 'group_by' and 'target_column'.")
            if validated.group_by not in df.columns:
                raise KeyError(f"Group column '{validated.group_by}' not in CSV.")
            if validated.target_column not in df.columns:
                raise KeyError(f"Target column '{validated.target_column}' not in CSV.")
            if not pd.api.types.is_numeric_dtype(df[validated.target_column]):
                raise TypeError(f"Target column '{validated.target_column}' must be numeric.")

            g = df.groupby(validated.group_by)[validated.target_column].mean().round(4).to_dict()
            return {
                "group_by": validated.group_by,
                "target_column": validated.target_column,
                "group_means": {str(k): float(v) for k, v in g.items()},
            }

        raise ValueError(f"Unsupported operation: {op}")

    def run(self, **kwargs) -> Dict[str, Any]:
        """Validate inputs, contain filesystem access, and execute descriptive analytics within timeout."""
        try:
            validated = AnalyseCSVInput(**kwargs)
        except ValidationError as e:
            return {
                "success": False,
                "error": f"Schema validation error: {str(e)}",
                "validation_error": True,
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Invalid input parameters: {str(e)}",
                "validation_error": True,
            }

        try:
            target_path = self._resolve_and_validate_path(validated.file_path)
        except Exception as e:
            return {"success": False, "error": str(e), "file_path": validated.file_path}

        def _timed_worker():
            df = pd.read_csv(target_path, nrows=validated.max_rows)
            return self._execute_operation(df, validated)

        # Execute inside thread pool sandbox with strict timeout
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(_timed_worker)
            try:
                result_data = future.result(timeout=EXECUTION_TIMEOUT_SEC)
                return {
                    "success": True,
                    "operation": validated.operation,
                    "file": target_path.name,
                    "data": result_data,
                }
            except concurrent.futures.TimeoutError:
                return {
                    "success": False,
                    "error": f"Execution timed out after {EXECUTION_TIMEOUT_SEC}s.",
                }
            except Exception as e:
                return {
                    "success": False,
                    "error": f"Analysis error: {str(e)}",
                    "operation": validated.operation,
                }
