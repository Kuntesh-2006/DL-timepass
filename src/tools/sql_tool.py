"""Read-only SQLite query tool with regex lock (Rule 8)."""

from pathlib import Path
import re
import sqlite3
from typing import Any, Dict


class ReadOnlySQLTool:
    """Read-only SQL query execution tool restricted exclusively to SELECT queries."""

    FORBIDDEN_KEYWORDS = re.compile(
        r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|REPLACE|ATTACH|DETACH|PRAGMA|EXEC)\b",
        re.IGNORECASE,
    )

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)

    def run(self, query: str, max_rows: int = 10) -> Dict[str, Any]:
        """Execute a read-only SQL query on the database."""
        query_stripped = query.strip().rstrip(";")

        if not query_stripped.upper().startswith("SELECT"):
            return {"success": False, "error": "Only SELECT queries are permitted"}

        if self.FORBIDDEN_KEYWORDS.search(query_stripped):
            return {"success": False, "error": "Query contains forbidden modification keywords"}

        if not self.db_path.exists():
            return {"success": False, "error": f"Database file not found: {self.db_path}"}

        try:
            # Open in read-only URI mode
            uri = f"file:{self.db_path.resolve()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=3.0)
            cursor = conn.cursor()
            cursor.execute(query_stripped)
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            rows = cursor.fetchmany(max_rows)
            conn.close()

            return {
                "success": True,
                "columns": columns,
                "rows": [list(r) for r in rows],
                "row_count": len(rows),
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
