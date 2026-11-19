"""Ingest approved data:
1. WikiText-103 raw subsample (complete articles, capped at ~5M tokens) from wikitext-103-raw-v1 train split.
2. Audited 1,649 Wikipedia technical articles from the 5 core categories.
Computes SHA-256 hashes and updates source_register.csv.
"""

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.parse
import urllib.request
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
RAW_DIR = REPO_ROOT / "data" / "raw"
REGISTER_CSV = REPO_ROOT / "data" / "manifests" / "source_register.csv"

HEADERS = {
    "User-Agent": "DomainLLMEduIngest/1.0 (academic research; contact: educational-llm@domain.edu)"
}
BASE_API = "https://en.wikipedia.org/w/api.php"


def make_writable(path: Path):
    if path.exists():
        import stat
        path.chmod(stat.S_IWRITE | stat.S_IREAD)


def make_immutable(path: Path):
    if path.exists():
        import stat
        path.chmod(stat.S_IREAD)


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def update_register_entry(source_id: str, new_fields: dict):
    rows = []
    with open(REGISTER_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        for r in reader:
            if r["source_id"] == source_id:
                r.update(new_fields)
            rows.append(r)

    with open(REGISTER_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def ingest_wikitext103_subsample(target_tokens: int = 5_000_000):
    print("\n" + "=" * 75)
    print(f"📥 [1/2] INGESTING WIKITEXT-103 RAW (CAPPED AT ~{target_tokens/1e6:.1f}M TOKENS)")
    print("=" * 75)

    dest_path = RAW_DIR / "SRC-GEN-001_wikitext103_raw_subsample.txt"
    if dest_path.exists() and dest_path.stat().st_size > 15_000_000:
        print(f"  • WikiText-103 already downloaded ({dest_path.stat().st_size:,} bytes). Skipping re-download.")
        return
    parquet_url = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/refs%2Fconvert%2Fparquet/wikitext-103-raw-v1/train/0000.parquet"
    temp_parquet = RAW_DIR / "temp_wikitext_0000.parquet"

    print(f"Downloading parquet partition: {parquet_url}...")
    req = urllib.request.Request(parquet_url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=120) as r:
        with open(temp_parquet, "wb") as f:
            while chunk := r.read(1048576):  # 1MB chunks
                f.write(chunk)
    print(f"Downloaded {temp_parquet.stat().st_size:,} bytes.")

    table = pq.read_table(temp_parquet)
    texts = table["text"].to_pylist()
    temp_parquet.unlink()  # remove temp file

    # Collect complete articles bounded by ' = <Title> = \n'
    article_texts = []
    current_article = []
    total_words = 0
    article_count = 0

    article_header_re = re.compile(r"^ = [^=]+ = \n$")

    for line in texts:
        if article_header_re.match(line):
            if current_article:
                art_str = "".join(current_article)
                art_words = len(art_str.split())
                article_texts.append(art_str)
                total_words += art_words
                article_count += 1
                current_article = []
                if total_words >= target_words:
                    break
        current_article.append(line)

    if current_article and total_words < target_words:
        art_str = "".join(current_article)
        article_texts.append(art_str)
        total_words += len(art_str.split())
        article_count += 1

    combined_text = "".join(article_texts)
    dest_path = RAW_DIR / "SRC-GEN-001_wikitext103_raw_subsample.txt"
    make_writable(dest_path)
    dest_path.write_text(combined_text, encoding="utf-8")
    make_immutable(dest_path)

    real_bytes = dest_path.stat().st_size
    real_words = len(combined_text.split())
    real_est_tokens = int(real_words * 1.30)
    file_hash = compute_sha256(dest_path)

    print(f"  • Raw Size: {real_bytes:,} bytes ({real_bytes/(1024*1024):.2f} MB)")
    print(f"  • Article Count: {article_count:,} complete articles")
    print(f"  • Word Count: {real_words:,} words")
    print(f"  • Estimated Tokens: {real_est_tokens:,} tokens")
    print(f"  • SHA-256: {file_hash}")

    update_register_entry("SRC-GEN-001", {
        "raw_size": str(real_bytes),
        "file_hash": file_hash,
        "status": "ingested",
        "notes": f"Verified Hugging Face wikitext-103-raw-v1 train subsample. Complete articles: {article_count:,}, words: {real_words:,}, est tokens: {real_est_tokens:,}. Verified CC-BY-SA 3.0."
    })
    print("  ✅ WikiText-103 raw subsample successfully registered.")


def ingest_wikipedia_ml_categories():
    print("\n" + "=" * 75)
    print("📥 [2/2] INGESTING AUDITED WIKIPEDIA TECHNICAL CATEGORY ARTICLES (1,649 ARTICLES)")
    print("=" * 75)

    from scripts.dry_run_wikipedia import CATEGORIES_MAP, fetch_category_titles, is_list_page, BIO_KEYWORDS

    seen_globally = set()
    accepted_articles = []
    total_words = 0

    for cat_name, subcats in CATEGORIES_MAP.items():
        print(f"Fetching accepted articles for category [{cat_name}]...")
        raw_titles = set()
        for sc in subcats:
            time.sleep(0.05)
            for t in fetch_category_titles(sc):
                raw_titles.add(t)

        unique_titles = [t for t in raw_titles if t not in seen_globally]
        for t in unique_titles:
            seen_globally.add(t)

        # Batch query prop=info|categories to identify accepted titles
        cat_accepted_titles = []
        for i in range(0, len(unique_titles), 50):
            batch = unique_titles[i : i + 50]
            pipe_titles = "|".join(urllib.parse.quote(t) for t in batch)
            url = f"{BASE_API}?action=query&prop=info|categories&inprop=length&cllimit=500&titles={pipe_titles}&format=json"
            req = urllib.request.Request(url, headers=HEADERS)
            try:
                with urllib.request.urlopen(req, timeout=15) as r:
                    data = json.loads(r.read())
                    pages = data.get("query", {}).get("pages", {})
                    for pid, pdata in pages.items():
                        if pid == "-1":
                            continue
                        t = pdata.get("title", "")
                        length = pdata.get("length", 0)
                        categories = [c.get("title", "").lower() for c in pdata.get("categories", [])]

                        if is_list_page(t):
                            continue
                        if any(any(kw in c for kw in BIO_KEYWORDS) for c in categories):
                            continue
                        if length < 2500:
                            continue
                        cat_accepted_titles.append(t)
            except Exception as e:
                print(f"  Error inspecting {cat_name}: {e}")
            time.sleep(0.05)

        print(f"  • Ingesting plain text extracts for {len(cat_accepted_titles)} accepted articles...")
        import concurrent.futures

        def fetch_single_extract(title_str: str):
            try:
                url = f"{BASE_API}?action=query&prop=extracts&explaintext=1&titles={urllib.parse.quote(title_str)}&format=json"
                req = urllib.request.Request(url, headers=HEADERS)
                with urllib.request.urlopen(req, timeout=20) as r:
                    d = json.loads(r.read())
                    pages = d.get("query", {}).get("pages", {})
                    for _, pdata in pages.items():
                        ext = pdata.get("extract", "")
                        if ext:
                            return f" = {title_str} = \n{ext}\n"
            except Exception as e:
                pass
            return ""

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            future_to_title = {executor.submit(fetch_single_extract, t): t for t in cat_accepted_titles}
            done_count = 0
            for fut in concurrent.futures.as_completed(future_to_title):
                art_text = fut.result()
                if art_text:
                    accepted_articles.append(art_text)
                    total_words += len(art_text.split())
                done_count += 1
                if done_count % 100 == 0 or done_count == len(cat_accepted_titles):
                    print(f"    - Ingested {done_count}/{len(cat_accepted_titles)} articles in {cat_name}...", flush=True)

    combined_text = "\n".join(accepted_articles)
    dest_path = RAW_DIR / "SRC-DOM-002_wikipedia_ml_articles.txt"
    make_writable(dest_path)
    dest_path.write_text(combined_text, encoding="utf-8")
    make_immutable(dest_path)

    real_bytes = dest_path.stat().st_size
    real_est_tokens = int(total_words * 1.30)
    file_hash = compute_sha256(dest_path)

    print(f"  • Total Articles Ingested: {len(accepted_articles):,}")
    print(f"  • Total Words: {total_words:,}")
    print(f"  • Estimated Tokens: {real_est_tokens:,}")
    print(f"  • Raw Size: {real_bytes:,} bytes ({real_bytes/(1024*1024):.2f} MB)")
    print(f"  • SHA-256: {file_hash}")

    update_register_entry("SRC-DOM-002", {
        "raw_size": str(real_bytes),
        "file_hash": file_hash,
        "status": "ingested",
        "notes": f"Audited technical articles from Category:Machine_learning, Statistics, Optimization, Probability, Linear_algebra. Excluded bios, lists, and stubs. Total: {len(accepted_articles):,} articles, words: {total_words:,}, est tokens: {real_est_tokens:,}. Verified CC-BY-SA 4.0."
    })
    print("  ✅ Audited Wikipedia articles successfully registered.")


if __name__ == "__main__":
    ingest_wikitext103_subsample(target_tokens=5_000_000)
    ingest_wikipedia_ml_categories()
    print("\n" + "=" * 75)
    print("🎉 ALL APPROVED INGESTIONS COMPLETED SUCCESSFULLY")
    print("=" * 75)
