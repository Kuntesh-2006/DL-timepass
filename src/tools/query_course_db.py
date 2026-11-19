"""Tool: query_course_db (Phase 9 / Rule 8).

Executes safe, parameterized queries on the course SQLite database using:
1. Strict read-only SQLite URI mode (mode=ro)
2. Declared query templates instead of arbitrary free-form SQL
3. Strictly parameterized argument binding (preventing SQL injection)
4. Allowlisted tables ('curriculum', 'glossary', 'experiments') and column projections.
"""

from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field, ValidationError

ALLOWED_TEMPLATES = Literal[
    "get_curriculum_module",
    "search_curriculum_by_keyword",
    "list_all_curriculum",
    "get_glossary_term",
    "list_glossary_by_category",
    "get_experiment_by_name",
    "list_experiments_by_status",
    "get_top_experiments",
]

# Declared query templates mapping template_name -> (SQL parameterized query, expected param keys)
QUERY_TEMPLATES: Dict[str, Tuple[str, List[str]]] = {
    "get_curriculum_module": (
        "SELECT module_id, module_code, title, duration_weeks, topics, prerequisites "
        "FROM curriculum WHERE module_code = ? OR title = ? LIMIT 1",
        ["module_code", "title"],
    ),
    "search_curriculum_by_keyword": (
        "SELECT module_id, module_code, title, duration_weeks, topics "
        "FROM curriculum WHERE title LIKE ? OR topics LIKE ? LIMIT ?",
        ["keyword", "limit"],
    ),
    "list_all_curriculum": (
        "SELECT module_id, module_code, title, duration_weeks, prerequisites "
        "FROM curriculum ORDER BY module_id ASC LIMIT ?",
        ["limit"],
    ),
    "get_glossary_term": (
        "SELECT term_id, term, category, definition, formula "
        "FROM glossary WHERE LOWER(term) = LOWER(?) LIMIT 1",
        ["term"],
    ),
    "list_glossary_by_category": (
        "SELECT term_id, term, category, definition, formula "
        "FROM glossary WHERE LOWER(category) = LOWER(?) LIMIT ?",
        ["category", "limit"],
    ),
    "get_experiment_by_name": (
        "SELECT experiment_id, name, description, model_size_m, baseline_metric, best_metric, status "
        "FROM experiments WHERE LOWER(name) = LOWER(?) LIMIT 1",
        ["name"],
    ),
    "list_experiments_by_status": (
        "SELECT experiment_id, name, model_size_m, baseline_metric, best_metric, status "
        "FROM experiments WHERE status = ? LIMIT ?",
        ["status", "limit"],
    ),
    "get_top_experiments": (
        "SELECT experiment_id, name, model_size_m, baseline_metric, best_metric, status "
        "FROM experiments ORDER BY best_metric ASC LIMIT ?",
        ["limit"],
    ),
}


class QueryCourseDBInput(BaseModel):
    """Pydantic JSON Schema for query_course_db tool."""

    template_name: ALLOWED_TEMPLATES = Field(
        ...,
        description="Pre-approved parameterized query template to execute.",
    )
    parameters: Optional[Dict[str, Any]] = Field(
        default_factory=dict,
        description="Key-value mapping of parameters corresponding to the chosen template.",
    )
    limit: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum rows to return (1 to 50).",
    )


class QueryCourseDBTool:
    """Allowlisted read-only SQLite database query tool."""

    def __init__(self, db_path: Optional[Path] = None):
        repo_root = Path(__file__).resolve().parent.parent.parent
        self.db_path = Path(db_path or (repo_root / "data" / "course_database.db")).resolve()

    def run(self, **kwargs) -> Dict[str, Any]:
        """Validate input parameters and execute parameterized read-only query."""
        try:
            validated = QueryCourseDBInput(**kwargs)
        except ValidationError as e:
            return {
                "success": False,
                "error": f"Schema validation error: {str(e)}",
                "validation_error": True,
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Invalid query input: {str(e)}",
                "validation_error": True,
            }

        template_name = validated.template_name
        if template_name not in QUERY_TEMPLATES:
            return {
                "success": False,
                "error": f"Forbidden template '{template_name}'. Available: {list(QUERY_TEMPLATES.keys())}",
            }

        if not self.db_path.exists():
            return {
                "success": False,
                "error": f"Database file not found at: {self.db_path}",
            }

        sql_pattern, required_params = QUERY_TEMPLATES[template_name]
        params = validated.parameters or {}
        limit = validated.limit

        # Assemble strictly parameterized argument tuple
        arg_list: List[Any] = []
        if template_name == "get_curriculum_module":
            code = str(params.get("module_code", params.get("code", "")))
            title = str(params.get("title", code))
            arg_list = [code, title]

        elif template_name == "search_curriculum_by_keyword":
            kw = f"%{str(params.get('keyword', ''))}%"
            arg_list = [kw, kw, limit]

        elif template_name == "list_all_curriculum":
            arg_list = [limit]

        elif template_name == "get_glossary_term":
            term = str(params.get("term", ""))
            arg_list = [term]

        elif template_name == "list_glossary_by_category":
            cat = str(params.get("category", ""))
            arg_list = [cat, limit]

        elif template_name == "get_experiment_by_name":
            exp_name = str(params.get("name", ""))
            arg_list = [exp_name]

        elif template_name == "list_experiments_by_status":
            stat = str(params.get("status", "completed"))
            arg_list = [stat, limit]

        elif template_name == "get_top_experiments":
            arg_list = [limit]

        # Connect in read-only URI mode
        uri = f"file:{self.db_path.as_posix()}?mode=ro"
        try:
            conn = sqlite3.connect(uri, uri=True, timeout=3.0)
            cursor = conn.cursor()
            cursor.execute(sql_pattern, tuple(arg_list))
            col_names = [d[0] for d in cursor.description] if cursor.description else []
            rows = cursor.fetchall()
            conn.close()

            # Format rows as list of dicts
            results = [dict(zip(col_names, row)) for row in rows]
            return {
                "success": True,
                "template_name": template_name,
                "row_count": len(results),
                "columns": col_names,
                "results": results,
            }
        except sqlite3.OperationalError as e:
            return {
                "success": False,
                "error": f"Database operational error: {str(e)}",
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Database query failed: {str(e)}",
            }
