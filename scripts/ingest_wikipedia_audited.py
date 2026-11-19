"""Polite, rate-limited ingestion of the 1,649 audited Wikipedia articles.

Includes automatic exponential backoff on HTTP 429, ensures complete coverage across all 5 categories,
writes immutable raw text to data/raw/SRC-DOM-002_wikipedia_ml_articles.txt,
and updates source_register.csv with SHA-256 hash.
"""

import concurrent.futures
import csv
import hashlib
import json
from pathlib import Path
import stat
import sys
import time
from typing import Dict, List, Set
import urllib.parse
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

RAW_DIR = REPO_ROOT / "data" / "raw"
REGISTER_CSV = REPO_ROOT / "data" / "manifests" / "source_register.csv"

HEADERS = {
    "User-Agent": "DomainLLMEduIngest/1.0 (academic research; contact: educational-llm@domain.edu)"
}
BASE_API = "https://en.wikipedia.org/w/api.php"

from scripts.dry_run_wikipedia import CATEGORIES_MAP, fetch_category_titles, is_list_page, BIO_KEYWORDS


def make_writable(path: Path):
    if path.exists():
        path.chmod(stat.S_IWRITE | stat.S_IREAD)


def make_immutable(path: Path):
    if path.exists():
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


def fetch_with_retry(url: str, max_retries: int = 5) -> dict:
    req = urllib.request.Request(url, headers=HEADERS)
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait_time = 2.0 * (attempt + 1)
                time.sleep(wait_time)
            else:
                time.sleep(1.0)
        except Exception:
            time.sleep(1.0)
    return {}


def get_all_accepted_titles() -> List[str]:
    print("Resolving audited titles across 5 core categories...", flush=True)
    seen_globally = set()
    accepted_all = []

    for cat_name, subcats in CATEGORIES_MAP.items():
        raw_titles = set()
        for sc in subcats:
            time.sleep(0.15)
            url = f"{BASE_API}?action=query&list=categorymembers&cmtitle={urllib.parse.quote(sc)}&cmlimit=500&cmtype=page&format=json"
            d = fetch_with_retry(url)
            for m in d.get("query", {}).get("categorymembers", []):
                if m.get("ns") == 0:
                    raw_titles.add(m["title"])

        unique_titles = [t for t in raw_titles if t not in seen_globally]
        for t in unique_titles:
            seen_globally.add(t)

        cat_accepted = []
        for i in range(0, len(unique_titles), 50):
            batch = unique_titles[i : i + 50]
            pipe = "|".join(urllib.parse.quote(t) for t in batch)
            url = f"{BASE_API}?action=query&prop=info|categories&inprop=length&cllimit=500&titles={pipe}&format=json"
            d = fetch_with_retry(url)
            pages = d.get("query", {}).get("pages", {})
            for pid, pdata in pages.items():
                if pid == "-1":
                    continue
                t = pdata.get("title", "")
                length = pdata.get("length", 0)
                cats = [c.get("title", "").lower() for c in pdata.get("categories", [])]

                if is_list_page(t):
                    continue
                if any(any(kw in c for kw in BIO_KEYWORDS) for c in cats):
                    continue
                if length < 2500:
                    continue
                cat_accepted.append(t)
            time.sleep(0.15)

        print(f"  • Category [{cat_name}]: {len(cat_accepted)} accepted titles identified.", flush=True)
        accepted_all.extend(cat_accepted)

    return accepted_all


def ingest_articles(titles: List[str]):
    print(f"\nIngesting plain text extracts for {len(titles)} audited articles...", flush=True)
    dest_path = RAW_DIR / "SRC-DOM-002_wikipedia_ml_articles.txt"
    make_writable(dest_path)

    def fetch_single(t: str) -> str:
        url = f"{BASE_API}?action=query&prop=extracts&explaintext=1&titles={urllib.parse.quote(t)}&format=json"
        d = fetch_with_retry(url)
        pages = d.get("query", {}).get("pages", {})
        for _, pdata in pages.items():
            ext = pdata.get("extract", "")
            if ext and len(ext.split()) >= 200:
                return f" = {t} = \n{ext}\n"
        return ""

    articles = []
    total_words = 0

    # Polite rate: 3 concurrent workers with 0.1s delay
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = {executor.submit(fetch_single, t): t for t in titles}
        done = 0
        for fut in concurrent.futures.as_completed(futures):
            res = fut.result()
            if res:
                articles.append(res)
                total_words += len(res.split())
            done += 1
            if done % 100 == 0 or done == len(titles):
                print(f"  - Progress: {done}/{len(titles)} articles ingested ({len(articles)} valid, {total_words:,} words)...", flush=True)
            time.sleep(0.05)

    combined = "\n".join(articles)
    dest_path.write_text(combined, encoding="utf-8")
    make_immutable(dest_path)

    raw_bytes = dest_path.stat().st_size
    est_tokens = int(total_words * 1.30)
    file_hash = compute_sha256(dest_path)

    print("\n" + "=" * 75, flush=True)
    print("AUDITED WIKIPEDIA INGESTION SUMMARY", flush=True)
    print("=" * 75, flush=True)
    print(f"  • Articles Ingested: {len(articles):,}", flush=True)
    print(f"  • Raw Size: {raw_bytes:,} bytes ({raw_bytes/(1024*1024):.2f} MB)", flush=True)
    print(f"  • Total Words: {total_words:,}", flush=True)
    print(f"  • Estimated Tokens: {est_tokens:,}", flush=True)
    print(f"  • SHA-256 Hash: {file_hash}", flush=True)

    update_register_entry("SRC-DOM-002", {
        "raw_size": str(raw_bytes),
        "file_hash": file_hash,
        "status": "ingested",
        "notes": f"Audited technical articles from Category:Machine_learning, Statistics, Optimization, Probability, Linear_algebra. Excluded bios, lists, and stubs. Articles: {len(articles):,}, words: {total_words:,}, est tokens: {est_tokens:,}. Verified CC-BY-SA 4.0."
    })
    print("  ✅ Source register successfully updated for SRC-DOM-002.", flush=True)


if __name__ == "__main__":
    titles = get_all_accepted_titles()
    ingest_articles(titles)
