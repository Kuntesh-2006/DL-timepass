"""Corpus v2 Ingestion, Cleaning, Cross-Deduplication, Splitting, and Tokenization Pipeline.

Non-destructive: preserves data/raw/, data/processed/, artifacts/tokenizer/bpe_16k/,
and all existing checkpoints untouched.
"""

import csv
import hashlib
import io
import json
import re
import sys
import tarfile
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import yaml
from datasketch import MinHashLSH
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.clean import (
    apply_quality_filters,
    detect_language,
    fix_malformed_encoding,
    mask_pii,
    preserve_code_and_math_normalize,
    remove_boilerplate,
)
from src.data.deduplicate import (
    compute_content_sha256,
    create_minhash,
    exact_deduplicate,
    minhash_deduplicate,
)
from src.data.split import document_level_split

HEADERS = {"User-Agent": "DomainLLMEduIngest/2.0 (academic research; contact: educational-llm@domain.edu)"}
RAW_V2_DIR = REPO_ROOT / "data" / "raw_v2"
INTERIM_V2_DIR = REPO_ROOT / "data" / "interim_v2"
PROC_V2_DIR = REPO_ROOT / "data" / "processed_v2"
SHARDS_V2_DIR = PROC_V2_DIR / "shards"
REGISTER_V2_CSV = REPO_ROOT / "data" / "manifests" / "source_register_v2.csv"
TOKENIZER_PATH = REPO_ROOT / "artifacts" / "tokenizer" / "bpe_16k" / "tokenizer.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def verify_v2_register(register_path: Path) -> List[Dict[str, str]]:
    """Step 1: Verify only approved sources are loaded and no rejected source is included."""
    approved = []
    with open(register_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("status") == "rejected":
                continue
            if row.get("status") in {"approved_pending_ingestion", "ingested"}:
                approved.append(row)
    assert len(approved) == 6, f"Expected 6 approved sources, got {len(approved)}"
    return approved


def _download_bytes(url: str, timeout: int = 120, max_retries: int = 5) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and attempt < max_retries - 1:
                time.sleep(2.5 * (attempt + 1))
            else:
                raise
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(1.5 * (attempt + 1))
            else:
                raise
    raise RuntimeError(f"Failed to download {url}")


def download_github_tarball_docs(
    repo: str,
    commit: str,
    out_file: Path,
    path_filter_fn,
    source_id: str,
) -> int:
    """Download pinned GitHub commit tarball and extract matching text/code/markdown files."""
    if out_file.exists() and out_file.stat().st_size > 50_000:
        # Count existing sections
        txt = out_file.read_text(encoding="utf-8", errors="ignore")
        return len(re.findall(r"(?m)^= .+ =$", txt))

    url = f"https://codeload.github.com/{repo}/tar.gz/{commit}"
    print(f"  Downloading {repo}@{commit} ...", flush=True)
    raw_bytes = _download_bytes(url, timeout=180)
    docs_written = 0
    sections: List[str] = []

    with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            # Strip top-level repo-<sha>/ prefix
            parts = member.name.split("/", 1)
            rel = parts[1] if len(parts) > 1 else parts[0]
            if not path_filter_fn(rel):
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            content = fobj.read().decode("utf-8", errors="ignore").strip()
            if len(content) < 120:
                continue
            title = f"{source_id}:{rel}"
            sections.append(f"= {title} =\n{content}\n")
            docs_written += 1

    if docs_written == 0:
        raise RuntimeError(f"Zero documents extracted from {repo}@{commit}")

    out_file.write_text("\n".join(sections), encoding="utf-8")
    return docs_written


def download_arxiv_abstracts(out_file: Path, max_per_cat: int = 800) -> int:
    """Fetch CC0-1.0 descriptive metadata & abstracts ONLY from arXiv API."""
    if out_file.exists() and out_file.stat().st_size > 50_000:
        txt = out_file.read_text(encoding="utf-8", errors="ignore")
        return len(re.findall(r"(?m)^= .+ =$", txt))

    categories = ["cs.LG", "stat.ML", "math.OC"]
    sections: List[str] = []
    seen_ids: Set[str] = set()
    ns = {"atom": "http://www.w3.org/2005/Atom"}

    for cat in categories:
        for start in range(0, max_per_cat, 200):
            url = (
                f"https://export.arxiv.org/api/query?"
                f"search_query=cat:{cat}&start={start}&max_results=200"
                f"&sortBy=submittedDate&sortOrder=descending"
            )
            print(f"  Fetching arXiv metadata {cat} start={start} ...", flush=True)
            xml_bytes = _download_bytes(url, timeout=60)
            root = ET.fromstring(xml_bytes)
            entries = root.findall("atom:entry", ns)
            if not entries:
                break
            for entry in entries:
                aid_el = entry.find("atom:id", ns)
                title_el = entry.find("atom:title", ns)
                sum_el = entry.find("atom:summary", ns)
                if aid_el is None or title_el is None or sum_el is None:
                    continue
                aid = aid_el.text.strip().split("/")[-1]
                if aid in seen_ids:
                    continue
                seen_ids.add(aid)
                title = " ".join(title_el.text.split())
                summary = " ".join(sum_el.text.split())
                if len(summary) >= 100:
                    sections.append(f"= arXiv:{aid} {title} =\n{summary}\n")
            time.sleep(3.1)  # Polite arXiv API rate limit

    if not sections:
        raise RuntimeError("Failed to fetch arXiv metadata/abstracts.")
    out_file.write_text("\n".join(sections), encoding="utf-8")
    return len(sections)


def download_wikipedia_categories(out_file: Path) -> int:
    """Fetch CC-BY-SA 4.0 Wikipedia extracts for Optimization, Statistical Inference, and Neural Networks."""
    if out_file.exists() and out_file.stat().st_size > 50_000:
        txt = out_file.read_text(encoding="utf-8", errors="ignore")
        return len(re.findall(r"(?m)^= .+ =$", txt))

    base_api = "https://en.wikipedia.org/w/api.php"
    cats = [
        "Category:Statistical_inference",
        "Category:Mathematical_optimization",
        "Category:Artificial_neural_networks",
        "Category:Bayesian_statistics",
        "Category:Convex_optimization",
    ]
    titles: List[str] = []
    seen_titles: Set[str] = set()
    for sc in cats:
        url = f"{base_api}?action=query&list=categorymembers&cmtitle={urllib.parse.quote(sc)}&cmlimit=300&cmtype=page&format=json"
        data = json.loads(_download_bytes(url, timeout=30).decode("utf-8"))
        for m in data.get("query", {}).get("categorymembers", []):
            if m.get("ns") == 0:
                t = m["title"]
                if t not in seen_titles and not t.lower().startswith("list of "):
                    seen_titles.add(t)
                    titles.append(t)
        time.sleep(0.2)

    sections: List[str] = []
    # Batch 20 titles per extracts API call
    for i in range(0, len(titles), 20):
        batch = titles[i : i + 20]
        joined = "|".join(batch)
        url = (
            f"{base_api}?action=query&prop=extracts&explaintext=1&exlimit=20"
            f"&titles={urllib.parse.quote(joined)}&format=json"
        )
        data = json.loads(_download_bytes(url, timeout=30).decode("utf-8"))
        for page in data.get("query", {}).get("pages", {}).values():
            t = page.get("title", "")
            ext = page.get("extract", "").strip()
            if t and len(ext) >= 200:
                sections.append(f"= {t} =\n{ext}\n")
        time.sleep(1.0)

    if not sections:
        raise RuntimeError("Failed to fetch Wikipedia extracts.")
    out_file.write_text("\n".join(sections), encoding="utf-8")
    return len(sections)


def parse_raw_v2_file(path: Path, source_id: str, stream: str, license_str: str) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    parts = re.split(r"(?m)^= ([^\n=]+) =\s*$", text)
    docs: List[Dict[str, Any]] = []
    for i in range(1, len(parts), 2):
        title = parts[i].strip()
        body = parts[i + 1].strip() if i + 1 < len(parts) else ""
        if body:
            docs.append({
                "doc_id": f"{source_id}_{len(docs)+1:06d}",
                "source_id": source_id,
                "parent_file": f"{source_id}_{title}",
                "title": title,
                "stream": stream,
                "license": license_str,
                "text": f"= {title} =\n{body}",
            })
    return docs


def load_corpus_v1() -> Tuple[Dict[str, List[Dict[str, Any]]], Set[str], MinHashLSH]:
    """Load existing corpus_v1 splits and build exact + MinHash LSH index for cross-dedup."""
    v1_splits: Dict[str, List[Dict[str, Any]]] = {}
    v1_hashes: Set[str] = set()
    lsh = MinHashLSH(threshold=0.85, num_perm=128)
    idx_counter = 0

    for sp in ("train", "val", "test"):
        p = REPO_ROOT / "data" / "processed" / f"{sp}.jsonl"
        items = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        v1_splits[sp] = items
        for d in items:
            txt = d.get("text", "")
            h = d.get("content_sha256") or compute_content_sha256(txt)
            v1_hashes.add(h)
            mh = create_minhash(txt, num_perm=128, shingle_size=5, shingle_type="word", seed=42)
            lsh.insert(f"v1_{idx_counter}", mh)
            idx_counter += 1

    return v1_splits, v1_hashes, lsh


def encode_split_to_bin(docs: List[Dict[str, Any]], tok: Tokenizer, out_bin: Path) -> Dict[str, Any]:
    eos_id = tok.token_to_id("<eos>") or 2
    vocab_size = tok.get_vocab_size()
    all_ids: List[int] = []
    for d in docs:
        ids = tok.encode(d["text"]).ids
        all_ids.extend(ids)
        all_ids.append(eos_id)
    arr = np.array(all_ids, dtype=np.uint16)
    assert arr.size == 0 or int(arr.max()) < vocab_size, "Token ID exceeded vocabulary size!"
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(out_bin)
    return {
        "file_name": out_bin.name,
        "file_path": str(out_bin),
        "num_documents": len(docs),
        "num_tokens": int(arr.size),
        "file_size_bytes": int(out_bin.stat().st_size),
        "sha256": sha256_file(out_bin),
    }


def check_leakage(train_docs: List[Dict[str, Any]], v1_val: List[Dict[str, Any]], v1_test: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Verify zero exact or high n-gram overlap against frozen_eval, real_world_agent_eval, and v1 val/test."""
    def five_grams(t: str) -> Set[str]:
        w = [x for x in t.lower().split() if x]
        return {" ".join(w[i : i + 5]) for i in range(max(0, len(w) - 4))} if len(w) >= 5 else set()

    eval_texts: List[Tuple[str, str]] = []
    for fp in (REPO_ROOT / "data" / "eval" / "frozen_eval").glob("*.jsonl"):
        if fp.name == "manifest.json":
            continue
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            q = d.get("instruction") or d.get("task") or d.get("query") or d.get("prompt") or d.get("adversarial_prompt") or ""
            if q.strip():
                eval_texts.append((f"frozen:{fp.name}", q.strip()))
    for line in (REPO_ROOT / "data" / "eval" / "real_world_agent_eval.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            eval_texts.append(("real_world_eval", d["question"].strip()))

    eval_hashes = {hashlib.sha256(t.lower().encode("utf-8")).hexdigest() for _, t in eval_texts}
    eval_5g = [(src, five_grams(t)) for src, t in eval_texts]
    v1_sealed_hashes = {d.get("content_sha256") or compute_content_sha256(d["text"]) for d in v1_val + v1_test}

    exact_eval_hits = 0
    exact_v1_sealed_hits = 0
    max_jaccard = 0.0

    for d in train_docs:
        txt = d["text"]
        h_low = hashlib.sha256(txt.strip().lower().encode("utf-8")).hexdigest()
        h_norm = d.get("content_sha256") or compute_content_sha256(txt)
        if h_low in eval_hashes:
            exact_eval_hits += 1
        if h_norm in v1_sealed_hashes:
            exact_v1_sealed_hits += 1
        fg = five_grams(txt)
        if not fg:
            continue
        for _, eg in eval_5g:
            if not eg:
                continue
            inter = len(fg & eg)
            if inter:
                sim = inter / len(fg | eg)
                if sim > max_jaccard:
                    max_jaccard = sim

    assert exact_eval_hits == 0, f"Leakage gate failed: {exact_eval_hits} exact eval matches!"
    assert exact_v1_sealed_hits == 0, f"Leakage gate failed: {exact_v1_sealed_hits} sealed v1 val/test matches!"
    assert max_jaccard < 0.40, f"Leakage gate failed: max 5-gram Jaccard {max_jaccard:.4f} >= 0.40!"
    return {
        "eval_items_checked": len(eval_texts),
        "v1_sealed_docs_checked": len(v1_sealed_hashes),
        "exact_eval_matches": exact_eval_hits,
        "exact_v1_sealed_matches": exact_v1_sealed_hits,
        "max_5gram_jaccard": round(max_jaccard, 4),
        "status": "PASS",
    }


def main():
    print("=== STEP 1: PRE-EXECUTION CHECKS ===")
    approved = verify_v2_register(REGISTER_V2_CSV)
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "data.yaml").read_text(encoding="utf-8"))["stages"]
    RAW_V2_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_V2_DIR.mkdir(parents=True, exist_ok=True)
    PROC_V2_DIR.mkdir(parents=True, exist_ok=True)
    SHARDS_V2_DIR.mkdir(parents=True, exist_ok=True)

    print("=== STEP 2: DOWNLOADING 6 APPROVED SOURCES INTO data/raw_v2/ ===")
    src_specs = {
        "SRC-V2-DOM-001": (
            RAW_V2_DIR / "SRC-V2-DOM-001_d2l_en.txt",
            "domain",
            "CC-BY-SA-4.0",
            lambda p: download_github_tarball_docs(
                "d2l-ai/d2l-en",
                "23d7a5aeccee",
                p,
                lambda rel: rel.endswith(".md") and rel.startswith("chapter_"),
                "SRC-V2-DOM-001",
            ),
        ),
        "SRC-V2-COD-001": (
            RAW_V2_DIR / "SRC-V2-COD-001_pytorch_tutorials.txt",
            "code",
            "BSD-3-Clause",
            lambda p: download_github_tarball_docs(
                "pytorch/tutorials",
                "5277794075fd",
                p,
                lambda rel: (rel.endswith(".py") or rel.endswith(".rst"))
                and any(rel.startswith(d) for d in ("beginner_source/", "intermediate_source/", "advanced_source/")),
                "SRC-V2-COD-001",
            ),
        ),
        "SRC-V2-DOM-002": (
            RAW_V2_DIR / "SRC-V2-DOM-002_sklearn_user_guide.txt",
            "domain",
            "BSD-3-Clause",
            lambda p: download_github_tarball_docs(
                "scikit-learn/scikit-learn",
                "99aac4ff0988",
                p,
                lambda rel: rel.startswith("doc/modules/") and rel.endswith(".rst"),
                "SRC-V2-DOM-002",
            ),
        ),
        "SRC-V2-DOM-003": (
            RAW_V2_DIR / "SRC-V2-DOM-003_scipy_tutorials.txt",
            "domain",
            "BSD-3-Clause",
            lambda p: download_github_tarball_docs(
                "scipy/scipy",
                "4cf116dddc7c",
                p,
                lambda rel: rel.startswith("doc/source/tutorial/") and rel.endswith(".rst"),
                "SRC-V2-DOM-003",
            ),
        ),
        "SRC-V2-DOM-004": (
            RAW_V2_DIR / "SRC-V2-DOM-004_arxiv_abstracts.txt",
            "domain",
            "CC0-1.0",
            lambda p: download_arxiv_abstracts(p, max_per_cat=800),
        ),
        "SRC-V2-DOM-005": (
            RAW_V2_DIR / "SRC-V2-DOM-005_wikipedia_stats_opt.txt",
            "domain",
            "CC-BY-SA-4.0",
            lambda p: download_wikipedia_categories(p),
        ),
    }

    raw_docs: List[Dict[str, Any]] = []
    source_stats: List[Dict[str, Any]] = []
    for row in approved:
        sid = row["source_id"]
        out_f, stream, lic, fn = src_specs[sid]
        count = fn(out_f)
        fhash = sha256_file(out_f)
        fsize = out_f.stat().st_size
        source_stats.append({
            "source_id": sid,
            "title": row["title"],
            "url": row["source_url"],
            "commit_or_release": row["commit_or_release"],
            "license": lic,
            "retrieval_date": "2026-11-30",
            "file_name": out_f.name,
            "raw_docs_parsed": count,
            "size_bytes": fsize,
            "sha256": fhash,
        })
        raw_docs.extend(parse_raw_v2_file(out_f, sid, stream, lic))

    print(f"Total raw corpus_v2 docs parsed: {len(raw_docs):,}")

    print("=== STEP 3: CLEANING, PII REDACTION & CROSS-DEDUP AGAINST corpus_v1 ===")
    cleaned_docs: List[Dict[str, Any]] = []
    lang_removed = 0
    qual_removed = 0
    pii_counts = Counter()

    for d in raw_docs:
        t = fix_malformed_encoding(d["text"])
        t = remove_boilerplate(t, cfg["cleaning"]["boilerplate_patterns"])
        t = preserve_code_and_math_normalize(t, max_consecutive_newlines=2)
        is_en, _, _ = detect_language(t, min_english_ratio=0.50, min_ascii_ratio=0.75)
        if not is_en:
            lang_removed += 1
            continue
        passed, _, _ = apply_quality_filters(
            t,
            config={
                "min_characters": 80,
                "min_words": 20,
                "max_words": 40000,
                "max_repetition_ratio": 0.35,
                "max_symbol_to_word_ratio": 0.45,
                "min_avg_word_length": 2.5,
                "max_avg_word_length": 18.0,
            },
        )
        if not passed:
            qual_removed += 1
            continue
        t, pii_d = mask_pii(t)
        for k, v in pii_d.items():
            pii_counts[k] += v
        d_clean = dict(d)
        d_clean["text"] = t
        d_clean["content_sha256"] = compute_content_sha256(t)
        cleaned_docs.append(d_clean)

    # Intra-v2 exact & MinHash dedup
    dedup_v2, exact_stats = exact_deduplicate(cleaned_docs, prioritize_domain=True)
    dedup_v2, minhash_stats = minhash_deduplicate(dedup_v2, threshold=0.85, num_perm=128, shingle_size=5)

    # Cross-corpus dedup against ALL 5,810 corpus_v1 docs
    v1_splits, v1_hashes, v1_lsh = load_corpus_v1()
    net_new_docs: List[Dict[str, Any]] = []
    cross_exact_removed = 0
    cross_near_removed = 0

    for d in dedup_v2:
        h = d["content_sha256"]
        if h in v1_hashes:
            cross_exact_removed += 1
            continue
        mh = create_minhash(d["text"], num_perm=128, shingle_size=5, shingle_type="word", seed=42)
        if v1_lsh.query(mh):
            cross_near_removed += 1
            continue
        net_new_docs.append(d)

    with open(INTERIM_V2_DIR / "corpus_v2_clean.jsonl", "w", encoding="utf-8") as f:
        for d in net_new_docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"Net-new corpus_v2 docs after cross-dedup: {len(net_new_docs):,}")

    print("=== STEP 4: DOCUMENT-LEVEL SPLIT & LEAKAGE VERIFICATION ===")
    v2_train, v2_val, v2_test = document_level_split(net_new_docs, train_ratio=0.85, val_ratio=0.075, test_ratio=0.075, seed=42)

    combined_train = v1_splits["train"] + v2_train
    combined_val = v1_splits["val"] + v2_val
    combined_test = v1_splits["test"] + v2_test

    for name, items in [
        ("train_v2", v2_train),
        ("val_v2", v2_val),
        ("test_v2", v2_test),
        ("combined_train", combined_train),
        ("combined_val", combined_val),
        ("combined_test", combined_test),
    ]:
        with open(PROC_V2_DIR / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

    leakage_res = check_leakage(combined_train, v1_splits["val"], v1_splits["test"])
    print("Leakage check:", leakage_res)

    print("=== STEP 5: TOKENIZATION WITH EXISTING bpe_16k TOKENIZER ===")
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    shards_meta = {
        "train_v2": encode_split_to_bin(v2_train, tok, SHARDS_V2_DIR / "train_v2_tokens.bin"),
        "val_v2": encode_split_to_bin(v2_val, tok, SHARDS_V2_DIR / "val_v2_tokens.bin"),
        "test_v2": encode_split_to_bin(v2_test, tok, SHARDS_V2_DIR / "test_v2_tokens.bin"),
        "combined_train": encode_split_to_bin(combined_train, tok, SHARDS_V2_DIR / "combined_train_tokens.bin"),
        "combined_val": encode_split_to_bin(combined_val, tok, SHARDS_V2_DIR / "combined_val_tokens.bin"),
        "combined_test": encode_split_to_bin(combined_test, tok, SHARDS_V2_DIR / "combined_test_tokens.bin"),
    }

    token_manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tokenizer_path": str(TOKENIZER_PATH),
        "tokenizer_vocab_size": tok.get_vocab_size(),
        "dtype": "uint16",
        "eos_id": tok.token_to_id("<eos>") or 2,
        "shards": shards_meta,
    }
    (REPO_ROOT / "data" / "manifests" / "token_shards_v2_manifest.json").write_text(
        json.dumps(token_manifest, indent=2), encoding="utf-8"
    )

    corpus_manifest = {
        "version": "corpus_v2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sources": source_stats,
        "pipeline_counts": {
            "raw_parsed": len(raw_docs),
            "language_removed": lang_removed,
            "quality_removed": qual_removed,
            "intra_v2_exact_removed": exact_stats["exact_duplicates_removed"],
            "intra_v2_minhash_removed": minhash_stats.get("near_duplicates_removed", 0),
            "cross_v1_exact_removed": cross_exact_removed,
            "cross_v1_minhash_removed": cross_near_removed,
            "net_new_unique_docs": len(net_new_docs),
        },
        "pii_redactions": dict(pii_counts),
        "leakage_check": leakage_res,
    }
    (REPO_ROOT / "data" / "manifests" / "corpus_v2_manifest.json").write_text(
        json.dumps(corpus_manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps({"shards": {k: v["num_tokens"] for k, v in shards_meta.items()}, "leakage": leakage_res}, indent=2))


if __name__ == "__main__":
    main()
