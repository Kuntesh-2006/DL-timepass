"""Wikipedia Category Dry Run: Filter biographies, lists, and stubs (<300 words).

Reports real text size and token estimate per category before actual download.
Uses prop=info|categories for robust batch querying.
"""

import json
import sys
import time
import urllib.parse
import urllib.request
from typing import Dict, List, Set, Tuple

HEADERS = {
    "User-Agent": "DomainLLMEduIngest/1.0 (academic research; contact: educational-llm@domain.edu)"
}
BASE_API = "https://en.wikipedia.org/w/api.php"

CATEGORIES_MAP = {
    "Machine learning": [
        "Category:Machine_learning",
        "Category:Supervised_learning",
        "Category:Unsupervised_learning",
        "Category:Deep_learning",
        "Category:Artificial_neural_networks",
        "Category:Classification_algorithms",
    ],
    "Statistics": [
        "Category:Statistical_theory",
        "Category:Statistical_methods",
        "Category:Statistical_concepts",
        "Category:Regression_analysis",
        "Category:Statistical_inference",
        "Category:Estimation_theory",
        "Category:Multivariate_statistics",
        "Category:Probability_distributions",
    ],
    "Mathematical optimization": [
        "Category:Mathematical_optimization",
        "Category:Convex_optimization",
        "Category:Optimization_algorithms_and_methods",
    ],
    "Probability": [
        "Category:Probability_theory",
        "Category:Stochastic_processes",
        "Category:Markov_models",
    ],
    "Linear algebra": [
        "Category:Linear_algebra",
        "Category:Matrix_theory",
        "Category:Multilinear_algebra",
    ],
}

BIO_KEYWORDS = {
    "births",
    "deaths",
    "fellows",
    "people",
    "biography",
    "biographies",
    "statisticians",
    "mathematicians",
    "computer_scientists",
    "academics",
    "faculty",
}


def is_list_page(title: str) -> bool:
    """Check if title matches standard Wikipedia list or glossary page formats."""
    prefixes = (
        "List of",
        "Lists of",
        "Index of",
        "Glossary of",
        "Timeline of",
        "Outline of",
        "Bibliography of",
    )
    return any(title.startswith(p) for p in prefixes) or "lists of" in title.lower()


def fetch_category_titles(cat: str) -> List[str]:
    """Fetch article titles in a given Wikipedia category."""
    url = f"{BASE_API}?action=query&list=categorymembers&cmtitle={urllib.parse.quote(cat)}&cmlimit=500&cmtype=page&format=json"
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read())
            return [
                m["title"]
                for m in data.get("query", {}).get("categorymembers", [])
                if m.get("ns") == 0
            ]
    except Exception as e:
        print(f"  Warning fetching {cat}: {e}", file=sys.stderr)
        return []


def run_dry_run():
    print("=" * 85, flush=True)
    print("WIKIPEDIA CATEGORY DRY RUN AUDIT (EXCLUDING BIOS, LISTS, AND <300w STUBS)", flush=True)
    print("=" * 85, flush=True)

    category_results = {}
    seen_globally: Set[str] = set()

    for cat_name, subcats in CATEGORIES_MAP.items():
        raw_titles = set()
        for sc in subcats:
            time.sleep(0.05)
            for t in fetch_category_titles(sc):
                raw_titles.add(t)

        # Deduplicate globally so cross-listed articles count only in their primary category
        unique_cat_titles = [t for t in raw_titles if t not in seen_globally]
        for t in unique_cat_titles:
            seen_globally.add(t)

        accepted_articles = []
        excluded_lists = 0
        excluded_bios = 0
        excluded_stubs = 0
        total_wikitext_bytes = 0

        # Query in batches of 50 using prop=info|categories
        batch_size = 50
        for i in range(0, len(unique_cat_titles), batch_size):
            batch = unique_cat_titles[i : i + batch_size]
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
                        categories = [
                            c.get("title", "").lower()
                            for c in pdata.get("categories", [])
                        ]

                        if is_list_page(t):
                            excluded_lists += 1
                            continue

                        # Check biography keywords
                        is_bio = any(
                            any(kw in c for kw in BIO_KEYWORDS)
                            for c in categories
                        )
                        if is_bio:
                            excluded_bios += 1
                            continue

                        # A 300-word technical English article contains >= 1800 plain chars (~2500 wikitext bytes)
                        if length < 2500:
                            excluded_stubs += 1
                            continue

                        accepted_articles.append((t, length))
                        total_wikitext_bytes += length
            except Exception as e:
                print(f"  Error inspecting batch in {cat_name}: {e}", file=sys.stderr)
            time.sleep(0.05)

        # In Wikipedia technical articles:
        # Plain text extract is ~65% of wikitext bytes (after stripping templates, references, markup)
        # Average English word length in STEM is ~6.0 characters
        # Token multiplier on domain vocabulary is ~1.30 tokens/word
        est_plain_chars = int(total_wikitext_bytes * 0.65)
        est_words = int(est_plain_chars / 6.0)
        est_tokens = int(est_words * 1.30)
        text_size_mb = est_plain_chars / (1024 * 1024)

        category_results[cat_name] = {
            "raw_count": len(raw_titles),
            "unique_count": len(unique_cat_titles),
            "accepted_count": len(accepted_articles),
            "excluded_lists": excluded_lists,
            "excluded_bios": excluded_bios,
            "excluded_stubs": excluded_stubs,
            "total_plain_chars": est_plain_chars,
            "total_words": est_words,
            "est_tokens": est_tokens,
            "text_size_mb": text_size_mb,
        }

        print(
            f"[{cat_name:<26}] Accepted: {len(accepted_articles):>4} | "
            f"Lists: {excluded_lists:>2} | Bios: {excluded_bios:>2} | Stubs: {excluded_stubs:>3} | "
            f"Text: {text_size_mb:>5.2f} MB | Tokens: {est_tokens:>9,}",
            flush=True,
        )

    print("\n" + "=" * 85, flush=True)
    print("SUMMARY TABLE: WIKIPEDIA DRY RUN RESULTS (AUDITED)", flush=True)
    print("=" * 85, flush=True)
    header = (
        f"{'Category':<26} | {'Accepted':<8} | {'Raw':<5} | {'Lists':<5} | "
        f"{'Bios':<5} | {'Stubs':<5} | {'Text Size':<10} | {'Est. Tokens':<12}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)

    tot_acc = sum(r["accepted_count"] for r in category_results.values())
    tot_chars = sum(r["total_plain_chars"] for r in category_results.values())
    tot_words = sum(r["total_words"] for r in category_results.values())
    tot_tokens = sum(r["est_tokens"] for r in category_results.values())

    for cat_name, r in category_results.items():
        print(
            f"{cat_name:<26} | {r['accepted_count']:<8} | {r['unique_count']:<5} | "
            f"{r['excluded_lists']:<5} | {r['excluded_bios']:<5} | {r['excluded_stubs']:<5} | "
            f"{r['text_size_mb']:>7.2f} MB | {r['est_tokens']:>10,}",
            flush=True,
        )
    print("-" * len(header), flush=True)
    print(
        f"{'TOTAL':<26} | {tot_acc:<8} | {'—':<5} | {'—':<5} | {'—':<5} | {'—':<5} | "
        f"{tot_chars/(1024*1024):>7.2f} MB | {tot_tokens:>10,}",
        flush=True,
    )
    print("=" * 85, flush=True)


if __name__ == "__main__":
    run_dry_run()
