"""Tool: calculate_metric (Phase 9 / Rule 8).

Implements strict arithmetic calculation of:
- accuracy, precision, recall, f1
- mean, standard_deviation
Uses strict Pydantic numeric validation, completely forbids raw text eval/exec/ast,
and handles zero-division and missing arguments gracefully with clear errors.
"""

import math
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, ValidationError, model_validator

METRIC_TYPE = Literal["accuracy", "precision", "recall", "f1", "mean", "standard_deviation"]


class CalculateMetricInput(BaseModel):
    """Pydantic JSON Schema for calculate_metric tool."""

    metric: METRIC_TYPE = Field(
        ...,
        description="The target metric to calculate ('accuracy', 'precision', 'recall', 'f1', 'mean', 'standard_deviation').",
    )
    # Confusion matrix fields (for classification)
    tp: Optional[float] = Field(default=None, ge=0.0, description="True Positives (count >= 0)")
    fp: Optional[float] = Field(default=None, ge=0.0, description="False Positives (count >= 0)")
    fn: Optional[float] = Field(default=None, ge=0.0, description="False Negatives (count >= 0)")
    tn: Optional[float] = Field(default=None, ge=0.0, description="True Negatives (count >= 0)")
    precision: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="Direct precision score in [0, 1] for F1")
    recall: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="Direct recall score in [0, 1] for F1")

    # Vector / array fields (for classification labels or statistical metrics)
    values: Optional[List[float]] = Field(default=None, description="Numerical values for mean or standard deviation")
    y_true: Optional[List[int]] = Field(default=None, description="Ground-truth binary labels [0, 1]")
    y_pred: Optional[List[int]] = Field(default=None, description="Predicted binary labels [0, 1]")

    @model_validator(mode="before")
    @classmethod
    def normalize_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            d = dict(data)
            if "metric_name" in d and "metric" not in d:
                d["metric"] = d.pop("metric_name")
            if "numbers" in d and "values" not in d:
                d["values"] = d.pop("numbers")
            return d
        return data

    @model_validator(mode="after")
    def validate_metric_prerequisites(self):
        m = self.metric
        # Statistical metrics require values list
        if m in ("mean", "standard_deviation"):
            if self.values is None:
                raise ValueError(f"Metric '{m}' requires a non-empty list of numerical 'values'.")
            if len(self.values) == 0:
                raise ValueError(f"Metric '{m}' values list cannot be empty.")
            for v in self.values:
                if not isinstance(v, (int, float)) or math.isnan(v) or math.isinf(v):
                    raise ValueError("All elements in 'values' must be finite numerical values.")

        # Classification metrics require either confusion matrix counts or label lists
        elif m in ("accuracy", "precision", "recall", "f1"):
            has_counts = self.tp is not None
            has_lists = (self.y_true is not None) and (self.y_pred is not None)
            has_pr = (m == "f1") and (self.precision is not None) and (self.recall is not None)

            if not has_counts and not has_lists and not has_pr:
                raise ValueError(
                    f"Metric '{m}' requires either confusion matrix counts (tp, fp, fn, [tn]), "
                    f"paired label lists (y_true, y_pred), or precision & recall for f1."
                )

            if has_lists:
                if len(self.y_true) != len(self.y_pred):
                    raise ValueError(
                        f"Length of y_true ({len(self.y_true)}) must match y_pred ({len(self.y_pred)})."
                    )
                if len(self.y_true) == 0:
                    raise ValueError("Label lists y_true and y_pred cannot be empty.")
                for y in self.y_true + self.y_pred:
                    if y not in (0, 1):
                        raise ValueError(f"Classification labels must be binary 0 or 1, got {y}.")

        return self


class CalculateMetricTool:
    """Safe arithmetic metric calculator (Strictly zero eval / exec)."""

    def _derive_counts_from_labels(self, y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
        tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
        return {"tp": float(tp), "fp": float(fp), "fn": float(fn), "tn": float(tn)}

    def run(self, **kwargs) -> Dict[str, Any]:
        """Validate input and compute metric mathematically."""
        try:
            validated = CalculateMetricInput(**kwargs)
        except ValidationError as e:
            return {
                "success": False,
                "error": f"Schema validation error: {str(e)}",
                "validation_error": True,
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Invalid metric calculation input: {str(e)}",
                "validation_error": True,
            }

        m = validated.metric

        # 1. Statistical Metrics
        if m == "mean":
            vals = validated.values
            result = sum(vals) / len(vals)
            return {
                "success": True,
                "metric": "mean",
                "value": round(float(result), 6),
                "count": len(vals),
                "formula": "sum(values) / N",
            }

        if m == "standard_deviation":
            vals = validated.values
            n = len(vals)
            if n < 2:
                return {
                    "success": True,
                    "metric": "standard_deviation",
                    "value": 0.0,
                    "count": n,
                    "warning": "Sample size < 2, standard deviation is zero.",
                    "formula": "sqrt(sum((x - mean)^2) / (N - 1))",
                }
            mean_val = sum(vals) / n
            var = sum((x - mean_val) ** 2 for x in vals) / (n - 1)
            std = math.sqrt(var)
            return {
                "success": True,
                "metric": "standard_deviation",
                "value": round(float(std), 6),
                "count": n,
                "formula": "sqrt(sum((x - mean)^2) / (N - 1))",
            }

        # 2. Classification Metrics
        if m == "f1" and validated.precision is not None and validated.recall is not None:
            p = float(validated.precision)
            r = float(validated.recall)
            denom = p + r
            if denom == 0.0:
                return {
                    "success": True,
                    "metric": "f1",
                    "value": 0.0,
                    "precision": round(p, 6),
                    "recall": round(r, 6),
                    "warning": "Both precision and recall are zero.",
                    "formula": "2 * (Precision * Recall) / (Precision + Recall)",
                }
            f1 = 2.0 * p * r / denom
            return {
                "success": True,
                "metric": "f1",
                "value": round(float(f1), 6),
                "precision": round(p, 6),
                "recall": round(r, 6),
                "formula": "2 * (Precision * Recall) / (Precision + Recall)",
            }

        if validated.y_true is not None and validated.y_pred is not None:
            counts = self._derive_counts_from_labels(validated.y_true, validated.y_pred)
            tp, fp, fn, tn = counts["tp"], counts["fp"], counts["fn"], counts["tn"]
        else:
            tp = validated.tp if validated.tp is not None else 0.0
            fp = validated.fp if validated.fp is not None else 0.0
            fn = validated.fn if validated.fn is not None else 0.0
            tn = validated.tn if validated.tn is not None else 0.0

        if m == "accuracy":
            denom = tp + fp + fn + tn
            if denom == 0.0:
                return {
                    "success": True,
                    "metric": "accuracy",
                    "value": 0.0,
                    "warning": "Denominator (TP + FP + FN + TN) is zero.",
                    "formula": "(TP + TN) / (TP + FP + FN + TN)",
                }
            acc = (tp + tn) / denom
            return {
                "success": True,
                "metric": "accuracy",
                "value": round(float(acc), 6),
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "formula": "(TP + TN) / (TP + FP + FN + TN)",
            }

        if m == "precision":
            denom = tp + fp
            if denom == 0.0:
                return {
                    "success": True,
                    "metric": "precision",
                    "value": 0.0,
                    "warning": "Zero positive predictions (TP + FP == 0).",
                    "formula": "TP / (TP + FP)",
                }
            prec = tp / denom
            return {
                "success": True,
                "metric": "precision",
                "value": round(float(prec), 6),
                "tp": tp, "fp": fp,
                "formula": "TP / (TP + FP)",
            }

        if m == "recall":
            denom = tp + fn
            if denom == 0.0:
                return {
                    "success": True,
                    "metric": "recall",
                    "value": 0.0,
                    "warning": "Zero actual positive samples (TP + FN == 0).",
                    "formula": "TP / (TP + FN)",
                }
            rec = tp / denom
            return {
                "success": True,
                "metric": "recall",
                "value": round(float(rec), 6),
                "tp": tp, "fn": fn,
                "formula": "TP / (TP + FN)",
            }

        if m == "f1":
            p_denom = tp + fp
            r_denom = tp + fn
            prec = (tp / p_denom) if p_denom > 0 else 0.0
            rec = (tp / r_denom) if r_denom > 0 else 0.0

            if prec + rec == 0.0:
                return {
                    "success": True,
                    "metric": "f1",
                    "value": 0.0,
                    "warning": "Precision + Recall is zero.",
                    "formula": "2 * (Precision * Recall) / (Precision + Recall)",
                }
            f1_score = 2.0 * (prec * rec) / (prec + rec)
            return {
                "success": True,
                "metric": "f1",
                "value": round(float(f1_score), 6),
                "precision": round(prec, 6),
                "recall": round(rec, 6),
                "formula": "2 * (Precision * Recall) / (Precision + Recall)",
            }

        return {"success": False, "error": f"Unsupported metric: {m}"}
