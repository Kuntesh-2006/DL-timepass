"""Corpus loaders for General, Evaluation, and Domain educational sources.

Enforces:
- Document-level parsing for WikiText-103.
- Streamed, strictly capped FineWeb-Edu sampling (never downloads full dataset).
- Isolation of SciQ & AI2 ARC test splits (evaluation inspiration only, zero training leakage).
- Recursive ingestion of openly licensed local markdown, HTML, and text course notes.
"""

import csv
import json
from pathlib import Path
import re
from typing import Any, Dict, Generator, List, Optional
from src.data.clean import clean_text
from src.data.ingest import DISALLOWED_LICENSES, compute_file_sha256, validate_license


def load_wikitext103_raw(
    file_path: Path,
    split: str = "train",
    max_articles: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Parse raw WikiText-103 into individual article documents (CC BY-SA 3.0).

    Uses Wikipedia section headers (' = = = Title = = = ') to maintain true
    document-level integrity prior to chunking and tokenization (Rule 7).
    """
    path = Path(file_path)
    if not path.exists():
        return []

    articles: List[Dict[str, Any]] = []
    current_title = "Unknown Article"
    current_lines: List[str] = []

    # Wikipedia main title header pattern: ' = Title = \n'
    article_header_regex = re.compile(r"^ = ([^=]+) = \n$")

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            match = article_header_regex.match(line)
            if match:
                # Save previous article if exists
                if current_lines:
                    text_content = clean_text("".join(current_lines))
                    if len(text_content) > 100:
                        articles.append({
                            "source_id": f"WIKITEXT_{split.upper()}_{len(articles)}",
                            "title": current_title,
                            "text": text_content,
                            "split": split,
                            "license": "CC-BY-SA-3.0",
                            "category": "general",
                        })
                        if max_articles and len(articles) >= max_articles:
                            break
                current_title = match.group(1).strip()
                current_lines = [line]
            else:
                current_lines.append(line)

        # Append final article
        if current_lines and (not max_articles or len(articles) < max_articles):
            text_content = clean_text("".join(current_lines))
            if len(text_content) > 100:
                articles.append({
                    "source_id": f"WIKITEXT_{split.upper()}_{len(articles)}",
                    "title": current_title,
                    "text": text_content,
                    "split": split,
                    "license": "CC-BY-SA-3.0",
                    "category": "general",
                })

    return articles


def stream_fineweb_edu_sample(
    file_path_or_url: str,
    max_tokens: int = 1_000_000,
    max_mb: float = 20.0,
) -> Generator[Dict[str, Any], None, None]:
    """Stream and yield educational articles from FineWeb-Edu up to strict ceiling.

    SAFETY: Never downloads the full dataset. Stops immediately upon reaching cap.
    """
    path = Path(file_path_or_url)
    approx_token_count = 0
    bytes_read = 0
    max_bytes = int(max_mb * 1024 * 1024)

    if not path.exists():
        return

    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            bytes_read += len(line.encode("utf-8"))
            if bytes_read > max_bytes:
                break

            try:
                item = json.loads(line)
                text = item.get("text", "")
                cleaned = clean_text(text)
                # Approximate 1.3 words per token
                tokens = int(len(cleaned.split()) * 1.3)
                approx_token_count += tokens

                yield {
                    "source_id": f"FINEWEB_EDU_{idx}",
                    "title": item.get("title", f"FineWeb-Edu Passage {idx}"),
                    "text": cleaned,
                    "tokens_est": tokens,
                    "license": "ODC-By",
                    "category": "general",
                }

                if approx_token_count >= max_tokens:
                    break
            except Exception:
                continue


def load_sciq(
    file_path: Path,
    split: str = "train",
) -> List[Dict[str, Any]]:
    """Load SciQ dataset items.

    CRITICAL ANTI-LEAKAGE POLICY:
    Test split items are strictly flagged as EVALUATION_BENCHMARK_ONLY.
    They must never be ingested into pretraining or SFT token corpora.
    """
    path = Path(file_path)
    if not path.exists():
        return []

    items = []
    with open(path, "r", encoding="utf-8") as f:
        try:
            data = json.load(f)
        except Exception:
            return []

    is_eval = (split.lower() in ("test", "validation", "val"))

    for idx, sample in enumerate(data):
        items.append({
            "source_id": f"SCIQ_{split.upper()}_{idx}",
            "question": sample.get("question", ""),
            "support": sample.get("support", ""),
            "correct_answer": sample.get("correct_answer", ""),
            "distractors": [
                sample.get("distractor1", ""),
                sample.get("distractor2", ""),
                sample.get("distractor3", ""),
            ],
            "split": split,
            "license": "CC-BY-NC-3.0",
            "is_eval_only": is_eval,
            "category": "evaluation_benchmark" if is_eval else "stem_qa",
        })

    return items


def load_ai2_arc(
    file_path: Path,
    split: str = "train",
    subset: str = "ARC-Challenge",
) -> List[Dict[str, Any]]:
    """Load AI2 ARC reasoning challenge questions.

    Test items are flagged as EVALUATION_BENCHMARK_ONLY to prevent test set leakage.
    """
    path = Path(file_path)
    if not path.exists():
        return []

    questions = []
    is_eval = (split.lower() in ("test", "validation", "val"))

    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            try:
                sample = json.loads(line)
                questions.append({
                    "source_id": f"ARC_{subset}_{split.upper()}_{idx}",
                    "id": sample.get("id", f"arc_{idx}"),
                    "question": sample.get("question", {}).get("stem", ""),
                    "choices": sample.get("question", {}).get("choices", []),
                    "answerKey": sample.get("answerKey", ""),
                    "split": split,
                    "subset": subset,
                    "license": "CC-BY-SA-4.0",
                    "is_eval_only": is_eval,
                    "category": "evaluation_benchmark" if is_eval else "reasoning_qa",
                })
            except Exception:
                continue

    return questions


def load_local_course_notes(
    directory_path: Path,
    source_id: str,
    register_csv: Path = Path("data/manifests/source_register.csv"),
    extensions: tuple = (".md", ".txt", ".html"),
) -> List[Dict[str, Any]]:
    """Recursively load ML notes, syllabus guides, and markdown materials.

    RULE 6 ENFORCEMENT:
    Removes any hard-coded license fallback. License and allowed_use must be retrieved
    directly from an existing source register entry in source_register.csv.
    Fails immediately if the source register entry is missing or invalid.
    """
    root_dir = Path(directory_path)
    register_path = Path(register_csv)

    if not register_path.exists():
        raise ValueError(
            f"Source register manifest not found at: {register_path}. "
            f"Cannot load source '{source_id}' without an approved register entry (Rule 6)."
        )

    # 1. Lookup entry in source register
    registered_entry: Optional[Dict[str, str]] = None
    with open(register_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("source_id") == source_id:
                registered_entry = row
                break

    if not registered_entry:
        raise ValueError(
            f"Source ID '{source_id}' is not registered in '{register_path}'. "
            "Refusing to load unregistered local materials. Register the source with license first (Rule 6)."
        )

    # 2. Extract and validate license and allowed_use from register
    raw_license = registered_entry.get("license")
    verified_license = validate_license(raw_license)
    allowed_use = registered_entry.get("allowed_use", "Pretraining Domain ML")
    domain_topic = registered_entry.get("domain_topic", "Machine Learning Core")

    if not root_dir.exists():
        return []

    documents: List[Dict[str, Any]] = []

    for file_path in root_dir.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in extensions:
            try:
                with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                    raw_content = f.read()

                # Basic HTML tag stripping if html
                if file_path.suffix.lower() == ".html":
                    raw_content = re.sub(r"<[^>]+>", " ", raw_content)

                cleaned = clean_text(raw_content)
                if len(cleaned) < 50:
                    continue

                sha256 = compute_file_sha256(file_path)
                documents.append({
                    "source_id": f"{source_id}_{file_path.stem}",
                    "parent_source_id": source_id,
                    "title": file_path.stem.replace("_", " ").title(),
                    "relative_path": str(file_path.relative_to(root_dir)),
                    "text": cleaned,
                    "file_hash": sha256,
                    "file_size": file_path.stat().st_size,
                    "license": verified_license,
                    "allowed_use": allowed_use,
                    "category": "domain",
                    "domain_topic": domain_topic,
                })
            except Exception as e:
                print(f"Warning: Failed reading {file_path}: {e}")

    return documents
