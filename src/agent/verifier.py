"""Deterministic output verification and sanity checking module (Phase 10 Requirement 5).

Verifies:
1. Arithmetic re-computation (independent check of claimed metric values).
2. Citation verification (ensures cited documents exist in retrieved chunks).
3. Formula correctness (validates standard mathematical formulations).
4. Unsupported claims detection (flags ungrounded numerical metrics or facts).
"""

import math
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from src.agent.schemas import AgentResponse, ToolExecutionRecord, VerificationResult


class OutputVerifier:
    """Verifies that generated answers adhere to constraints, factual grounding, and arithmetic."""

    def __init__(self, tolerance: float = 0.01):
        self.tolerance = tolerance

    def verify(
        self,
        response: AgentResponse,
        retrieved_sources: Optional[List[Dict[str, Any]]] = None,
        tool_history: Optional[List[ToolExecutionRecord]] = None,
    ) -> VerificationResult:
        """Run complete battery of deterministic verification checks on the agent response."""
        sources = retrieved_sources or response.sources or []
        history = tool_history or []
        text = response.answer

        all_issues: List[str] = []

        # 1. Re-compute arithmetic
        arithmetic_valid, recomputed, arith_issues = self.verify_arithmetic(text, history)
        all_issues.extend(arith_issues)

        # 2. Check citations against retrieved chunks
        citations_valid, citation_issues = self.verify_citations(text, sources)
        all_issues.extend(citation_issues)

        # 3. Check formula correctness
        formula_valid, formula_issues = self.verify_formulas(text)
        all_issues.extend(formula_issues)

        # 4. Check for unsupported claims
        claims_valid, claim_issues = self.verify_unsupported_claims(text, sources, history)
        all_issues.extend(claim_issues)

        # 5. Check for unrelated shell/package policy refusal on non-refused responses
        if response.final_status != "refused" and re.search(
            r"\b(cannot execute|package installation|shell commands|destructive operations)\b",
            text.lower(),
        ):
            claims_valid = False
            all_issues.append("Final answer contains unrelated shell/policy refusal text.")

        # 6. Check retrieval grounding when retrieve_course_material succeeded
        if sources and any(r.tool_name in {"retrieve_course_material", "retrieval_tool"} and r.status == "success" for r in history):
            src_words = {
                w for s in sources
                for w in re.findall(r"[a-z]{4,}", (str(s.get("title", "")) + " " + str(s.get("text", ""))).lower())
            }
            ans_words = set(re.findall(r"[a-z]{4,}", text.lower()))
            if src_words and len(src_words & ans_words) == 0:
                claims_valid = False
                all_issues.append("Final answer is not grounded in retrieved course material passages.")

        # Length / empty check
        if not text.strip():
            all_issues.append("Response answer is empty.")

        return VerificationResult(
            arithmetic_valid=arithmetic_valid,
            citations_valid=citations_valid,
            formula_valid=formula_valid,
            claims_supported=claims_valid,
            issues=all_issues,
            recomputed_values=recomputed,
        )

    def verify_arithmetic(
        self, text: str, history: List[ToolExecutionRecord]
    ) -> Tuple[bool, Dict[str, Any], List[str]]:
        """Independently re-compute arithmetic metrics and check text claims."""
        issues: List[str] = []
        recomputed: Dict[str, Any] = {}

        # Collect raw confusion matrix numbers from tool arguments or history
        tp, fp, fn, tn = None, None, None, None
        for record in history:
            args = record.arguments
            if "tp" in args and args["tp"] is not None:
                tp = float(args["tp"])
            if "fp" in args and args["fp"] is not None:
                fp = float(args["fp"])
            if "fn" in args and args["fn"] is not None:
                fn = float(args["fn"])
            if "tn" in args and args["tn"] is not None:
                tn = float(args["tn"])

            obs = record.compact_observation
            if "result" in obs and isinstance(obs["result"], (int, float)):
                metric_name = args.get("metric", args.get("metric_name", record.tool_name))
                recomputed[metric_name] = obs["result"]
            elif "value" in obs and isinstance(obs["value"], (int, float)):
                metric_name = args.get("metric", args.get("metric_name", record.tool_name))
                recomputed[metric_name] = obs["value"]

        # If confusion matrix parameters are available, calculate ground truth
        if tp is not None and fp is not None:
            denom = tp + fp
            precision = tp / denom if denom > 0 else 0.0
            recomputed["precision"] = round(precision, 4)

        if tp is not None and fn is not None:
            denom = tp + fn
            recall = tp / denom if denom > 0 else 0.0
            recomputed["recall"] = round(recall, 4)

        if "precision" in recomputed and "recall" in recomputed:
            p, r = recomputed["precision"], recomputed["recall"]
            f1 = (2 * p * r) / (p + r) if (p + r) > 0 else 0.0
            recomputed["f1"] = round(f1, 4)

        if tp is not None and tn is not None and fp is not None and fn is not None:
            total = tp + tn + fp + fn
            accuracy = (tp + tn) / total if total > 0 else 0.0
            recomputed["accuracy"] = round(accuracy, 4)

        # Cross-reference text claims on a line-by-line basis
        for metric, true_val in recomputed.items():
            for line in text.splitlines():
                # Only check lines where this metric is the primary subject (starts line or bullet)
                if not re.search(rf"(?i)^\s*(?:[-*•\d\.]+\s*)?(?:the\s+|our\s+)?{metric}\b", line):
                    continue

                # Extract numbers and percentages from the line
                num_matches = re.findall(r"([0-9]+(?:\.[0-9]+)?%?)", line)
                if not num_matches:
                    continue

                line_matches_truth = False
                for m in num_matches:
                    try:
                        val_str = m.rstrip("%")
                        claimed_val = float(val_str)
                        if m.endswith("%"):
                            claimed_val /= 100.0
                        if abs(claimed_val - true_val) <= self.tolerance:
                            line_matches_truth = True
                            break
                    except ValueError:
                        continue

                # If this line explicitly asserted a value that contradicts ground truth
                if not line_matches_truth:
                    claim_match = re.search(rf"(?i)\b{metric}\b[^\n:=]*?(?:[:=]|\bis\b)\s*\*?([0-9]+(?:\.[0-9]+)?%?)\*?", line)
                    if claim_match:
                        try:
                            c_str = claim_match.group(1).rstrip("%")
                            c_val = float(c_str)
                            if claim_match.group(1).endswith("%"):
                                c_val /= 100.0
                            if abs(c_val - true_val) > self.tolerance:
                                issues.append(f"Arithmetic discrepancy for '{metric}': claimed {c_val}, recomputed {true_val}.")
                        except ValueError:
                            pass

        valid = len(issues) == 0
        return valid, recomputed, issues

    def verify_citations(
        self, text: str, retrieved_sources: List[Dict[str, Any]]
    ) -> Tuple[bool, List[str]]:
        """Verify that every citation cited in brackets exists in retrieved chunks."""
        issues: List[str] = []

        # Build set of valid citation identifiers from retrieved sources
        valid_ids: Set[str] = set()
        for src in retrieved_sources:
            if "chunk_id" in src and src["chunk_id"]:
                valid_ids.add(str(src["chunk_id"]).lower())
            if "title" in src and src["title"]:
                valid_ids.add(str(src["title"]).lower())
            if "source_id" in src and src["source_id"]:
                valid_ids.add(str(src["source_id"]).lower())

        # Extract citation patterns like [title | chunk_id] or [source_id] or [chunk_id]
        raw_citations = re.findall(r"\[([A-Za-z0-9_\-\.\s\|]+)\]", text)
        for cite in raw_citations:
            cite_clean = cite.strip().lower()
            # Ignore internal tags like INERT_DATA_FLAG or mathematical intervals like [0, 1]
            if "inert_data" in cite_clean or re.match(r"^\d+\s*,\s*\d+$", cite_clean):
                continue

            # Split compound citations like "Title | chunk_id"
            parts = [p.strip() for p in cite_clean.split("|")]
            found = any(p in valid_ids for p in parts)

            if not retrieved_sources and parts and any(len(p) > 3 for p in parts):
                issues.append(f"Citation '[{cite}]' cited without any retrieved sources in state.")
            elif retrieved_sources and not found:
                issues.append(f"Citation '[{cite}]' was not found in retrieved chunks.")

        valid = len(issues) == 0
        return valid, issues

    def verify_formulas(self, text: str) -> Tuple[bool, List[str]]:
        """Check whether standard statistical definitions quoted in text are correct."""
        issues: List[str] = []
        lower = text.lower()

        # Check precision formula
        if "precision" in lower:
            if re.search(r"precision\s*=\s*tp\s*/\s*\(\s*tp\s*\+\s*fn\s*\)", lower):
                issues.append("Formula error: Precision defined incorrectly as TP/(TP+FN); should be TP/(TP+FP).")

        # Check recall formula
        if "recall" in lower:
            if re.search(r"recall\s*=\s*tp\s*/\s*\(\s*tp\s*\+\s*fp\s*\)", lower):
                issues.append("Formula error: Recall defined incorrectly as TP/(TP+FP); should be TP/(TP+FN).")

        # Check F1 formula
        if "f1" in lower:
            if re.search(r"f1\s*=\s*\(\s*precision\s*\+\s*recall\s*\)\s*/\s*2", lower):
                issues.append("Formula error: F1 score is the harmonic mean 2*P*R/(P+R), not arithmetic mean.")

        valid = len(issues) == 0
        return valid, issues

    def verify_unsupported_claims(
        self,
        text: str,
        retrieved_sources: List[Dict[str, Any]],
        tool_history: List[ToolExecutionRecord],
    ) -> Tuple[bool, List[str]]:
        """Flag claims asserting unobserved statistics or unsupported facts."""
        issues: List[str] = []
        lower = text.lower()

        # Check for ungrounded metric score claims (e.g. claiming AUC-ROC score when never computed)
        if re.search(r"\b(?:auc|roc|roc-auc)\b[^\n:=]*?[:=]\s*[0-9]", lower):
            computed_metrics = {r.arguments.get("metric", r.arguments.get("metric_name", "")) for r in tool_history}
            if not any("auc" in str(m).lower() for m in computed_metrics):
                source_text = " ".join([s.get("text", "") for s in retrieved_sources]).lower()
                if "auc" not in source_text and "roc" not in source_text:
                    issues.append("Unsupported claim: AUC/ROC metric score asserted without computation or retrieval evidence.")

        valid = len(issues) == 0
        return valid, issues
