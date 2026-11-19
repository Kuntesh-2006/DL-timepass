"""Allowlisted read-only tools with strict JSON schemas for educational agent (Phase 9 / Rule 8)."""

from src.tools.retrieve_course_material import RetrieveCourseMaterialTool, RetrieveCourseMaterialInput
from src.tools.calculate_metric import CalculateMetricTool, CalculateMetricInput
from src.tools.analyse_small_csv import AnalyseSmallCSVTool, AnalyseCSVInput
from src.tools.query_course_db import QueryCourseDBTool, QueryCourseDBInput, QUERY_TEMPLATES
from src.tools.seed_db import init_and_seed_database

# Backward compatibility aliases
from src.tools.calculator_tool import CalculatorTool
from src.tools.csv_tool import CSVInspectorTool
from src.tools.retrieval_tool import RetrievalTool
from src.tools.sql_tool import ReadOnlySQLTool

__all__ = [
    "RetrieveCourseMaterialTool",
    "RetrieveCourseMaterialInput",
    "CalculateMetricTool",
    "CalculateMetricInput",
    "AnalyseSmallCSVTool",
    "AnalyseCSVInput",
    "QueryCourseDBTool",
    "QueryCourseDBInput",
    "QUERY_TEMPLATES",
    "init_and_seed_database",
    "RetrievalTool",
    "CalculatorTool",
    "CSVInspectorTool",
    "ReadOnlySQLTool",
]
