import json
import re
import sys
from pathlib import Path
import random

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# We look for the matches in s5_docs before masking or in data/processed if they weren't masked yet,
id_pattern = re.compile(r"\b(?:\d{3}-\d{2}-\d{4}|\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4})\b")

from src.data.pipeline import parse_raw_sources, load_yaml
from src.data.clean import fix_malformed_encoding, remove_boilerplate, preserve_code_and_math_normalize, detect_language, apply_quality_filters
from src.data.deduplicate import exact_deduplicate, minhash_deduplicate

cfg = load_yaml(Path("configs/data.yaml"))
raw_docs = parse_raw_sources(Path("data/raw"))
clean_cfg = cfg["stages"]["cleaning"]

s1_docs = []
for d in raw_docs:
    t = d["text"]
    t = fix_malformed_encoding(t)
    t = remove_boilerplate(t, patterns=clean_cfg.get("boilerplate_patterns"))
    if t.strip():
        dc = dict(d); dc["text"] = t; s1_docs.append(dc)

s2_docs = []
for d in s1_docs:
    t = preserve_code_and_math_normalize(d["text"])
    if t.strip():
        dc = dict(d); dc["text"] = t; s2_docs.append(dc)

lang_cfg = cfg["stages"]["language"]
s3_docs = [d for d in s2_docs if detect_language(d["text"], approved_languages=["en"], min_english_ratio=0.70, min_ascii_ratio=0.85)[0]]
exact_docs, _ = exact_deduplicate(s3_docs, prioritize_domain=True)
near_docs, _ = minhash_deduplicate(exact_docs, threshold=0.85, prioritize_domain=True)

q_cfg = cfg["stages"]["quality_filters"]
s5_docs = []
for d in near_docs:
    passed, _, _ = apply_quality_filters(d["text"], config=q_cfg, domain_topic=d.get("stream", ""), source_id=d.get("source_id", ""))
    if passed:
        s5_docs.append(d)

print(f"Total documents entering Stage 6: {len(s5_docs)}")

matches = []
for d in s5_docs:
    txt = d.get("text", "")
    for m in id_pattern.finditer(txt):
        start = max(0, m.start() - 60)
        end = min(len(txt), m.end() + 60)
        ctx = txt[start:end].replace("\n", " ")
        matches.append({
            "doc_id": d.get("doc_id", ""),
            "title": d.get("title", ""),
            "matched": m.group(0),
            "context": ctx,
        })

print(f"Total national ID / card matches: {len(matches)}")
random.seed(42)
sampled = random.sample(matches, min(30, len(matches)))
for i, m in enumerate(sampled, 1):
    print(f"[{i:02d}] Doc: {m['doc_id']} | Title: {m['title'][:35]}")
    print(f"     Matched: {repr(m['matched'])}")
    print(f"     Context: ...{m['context']}...\n")
