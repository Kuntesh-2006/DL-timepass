"""Text cleaning, encoding normalization, language detection, quality filtering, and PII masking pipeline.

Follows AGENTS.md:
Configurable, auditable, deterministic steps driven by configs/data.yaml.
"""

from collections import Counter
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Set, Tuple
import unicodedata
import yaml


# Common English stopwords for deterministic language classification
ENGLISH_STOPWORDS = {
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for", "not", "on", "with",
    "he", "as", "you", "do", "at", "this", "but", "his", "by", "from", "they", "we", "say", "her", "she",
    "or", "an", "will", "my", "one", "all", "would", "there", "their", "what", "so", "up", "out", "if",
    "about", "who", "get", "which", "go", "me", "when", "make", "can", "like", "time", "no", "just", "him",
    "know", "take", "people", "into", "year", "your", "good", "some", "could", "them", "see", "other", "than",
    "then", "now", "look", "only", "come", "its", "over", "think", "also", "back", "after", "use", "two",
    "how", "our", "work", "first", "well", "way", "even", "new", "want", "because", "any", "these", "give",
    "day", "most", "us", "is", "are", "was", "were", "been", "has", "had", "does", "did", "more", "between",
}

# Common mojibake replacements for encoding repair
MOJIBAKE_MAP = {
    "â€™": "'",
    "â€˜": "'",
    "â€œ": '"',
    "â€\x9d": '"',
    "â€\x9c": '"',
    "â€”": "—",
    "â€“": "–",
    "â€¦": "…",
    "Ã©": "é",
    "Ã¨": "è",
    "Ã ": "à",
    "Ã¢": "â",
    "Ã¯": "ï",
    "Ã®": "î",
    "Ã§": "ç",
    "Ã´": "ô",
    "Ã¶": "ö",
    "Ã¼": "ü",
    "Ã¤": "ä",
    "Â": " ",
}


def fix_malformed_encoding(text: str) -> str:
    """Repair malformed UTF-8 mojibake, strip null bytes, and normalize control characters."""
    if not text:
        return ""

    # Strip null bytes and non-printable control characters (except newline, tab, cr)
    text = text.replace("\x00", "")
    text = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    # Replace known mojibake artifacts
    for corrupted, fixed in MOJIBAKE_MAP.items():
        if corrupted in text:
            text = text.replace(corrupted, fixed)

    return text


def remove_boilerplate(text: str, patterns: Optional[List[str]] = None) -> str:
    """Remove boilerplate text, Wikipedia edit markers, and navigation remnants."""
    if not text:
        return ""

    default_patterns = [
        r"\[edit\]",
        r"Jump to navigation",
        r"Jump to search",
        r"<!--[\s\S]*?-->",
        r"Retrieved from \"https?://[^\"]+\"",
        r"Cookie policy|Terms of use|Privacy policy",
    ]
    patterns_to_use = patterns if patterns is not None else default_patterns

    for pattern in patterns_to_use:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)

    return text


def preserve_code_and_math_normalize(
    text: str,
    normalize_unicode: str = "NFKC",
    max_consecutive_newlines: int = 2,
) -> str:
    """Normalize Unicode and whitespace while preserving code blocks and mathematical formulas.

    Extracts code blocks (```...```) and inline/display LaTeX ($...$, $$...$$) into placeholders,
    applies Unicode normalization and whitespace standardization to prose, then restores them.
    """
    if not text:
        return ""

    placeholders: Dict[str, str] = {}
    counter = 0

    # 1. Protect fenced code blocks (```lang ... ```)
    def code_repl(match: re.Match) -> str:
        nonlocal counter
        ph = f"__CODE_BLOCK_{counter}__"
        placeholders[ph] = match.group(0)
        counter += 1
        return ph

    text = re.sub(r"```[\s\S]*?```", code_repl, text)

    # 2. Protect display math ($$...$$ or \[...\])
    def display_math_repl(match: re.Match) -> str:
        nonlocal counter
        ph = f"__MATH_DISPLAY_{counter}__"
        placeholders[ph] = match.group(0)
        counter += 1
        return ph

    text = re.sub(r"\$\$[\s\S]*?\$\$", display_math_repl, text)
    text = re.sub(r"\\\[[\s\S]*?\\\]", display_math_repl, text)

    # 3. Protect inline math ($...$ or \(...\))
    def inline_math_repl(match: re.Match) -> str:
        nonlocal counter
        ph = f"__MATH_INLINE_{counter}__"
        placeholders[ph] = match.group(0)
        counter += 1
        return ph

    text = re.sub(r"(?<!\$)\$(?!\$)[^$\n]+(?<!\$)\$(?!\$)", inline_math_repl, text)
    text = re.sub(r"\\\([\s\S]*?\\\)", inline_math_repl, text)

    # 4. Normalize prose text Unicode
    if normalize_unicode:
        text = unicodedata.normalize(normalize_unicode, text)

    # 5. Standardize whitespace in prose
    text = re.sub(r"[\t\r\f\v]+", " ", text)
    lines = [re.sub(r" +", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)

    # 6. Compress excessive blank lines
    nl_limit = "\n" * (max_consecutive_newlines + 1)
    target_nl = "\n" * max_consecutive_newlines
    while nl_limit in text:
        text = text.replace(nl_limit, target_nl)

    # 7. Restore preserved blocks
    for ph, orig in placeholders.items():
        text = text.replace(ph, orig)

    return text.strip()


def mask_digit_run_matrices(text: str) -> str:
    """Mask long concatenated unspaced digit sequences in Wikipedia tables/matrices.

    Excludes patterns containing decimal points (preserving float vectors and code outputs).
    Replaces bracketed runs of 12+ consecutive digits with '[dense_matrix_sequence]'.
    """
    if not text:
        return ""

    def _repl(match: re.Match) -> str:
        inner = match.group(1)
        # If bracketed content contains a decimal point, leave it unchanged (e.g. float arrays)
        if "." in inner:
            return match.group(0)
        # Check if there is an unbroken digit sequence of 12 or more digits
        if re.search(r"\d{12,}", inner):
            return "[dense_matrix_sequence]"
        return match.group(0)

    return re.sub(r"\[([^\]]+)\]", _repl, text)


def clean_text(text: str) -> str:
    """Backward-compatible standard cleaning function."""
    fixed = fix_malformed_encoding(text)
    unboiler = remove_boilerplate(fixed)
    return preserve_code_and_math_normalize(unboiler)


def detect_language(
    text: str,
    approved_languages: Optional[List[str]] = None,
    min_english_ratio: float = 0.50,
    min_ascii_ratio: float = 0.75,
) -> Tuple[bool, str, float]:
    """Detect language and check compliance with approved language list (Rule: English only).

    Computes ASCII character ratio and English stopword density.
    """
    if approved_languages is None:
        approved_languages = ["en"]

    if not text.strip():
        return False, "unknown", 0.0

    # 1. ASCII printable ratio check
    ascii_chars = sum(1 for c in text if ord(c) < 128)
    total_chars = len(text)
    ascii_ratio = ascii_chars / total_chars if total_chars > 0 else 0.0

    # 2. English stopword frequency check
    words = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    if not words:
        return False, "unknown", 0.0

    stopword_hits = sum(1 for w in words if w in ENGLISH_STOPWORDS)
    stopword_ratio = stopword_hits / len(words)

    # Combined confidence score
    confidence = (ascii_ratio * 0.4) + (min(stopword_ratio / 0.15, 1.0) * 0.6)

    detected_lang = "en" if (ascii_ratio >= min_ascii_ratio and stopword_ratio >= 0.04) else "other"
    is_approved = detected_lang in approved_languages and confidence >= min_english_ratio

    return is_approved, detected_lang, round(confidence, 4)


def mask_pii(
    text: str,
    redaction_tokens: Optional[Dict[str, str]] = None,
) -> Tuple[str, Dict[str, int]]:
    """Detect and mask Personally Identifiable Information (PII) with reported counts."""
    if not text:
        return "", {"email": 0, "phone": 0, "id": 0, "ip": 0}

    tokens = {
        "email": "[EMAIL_REDACTED]",
        "phone": "[PHONE_REDACTED]",
        "id": "[ID_REDACTED]",
        "ip": "[IP_REDACTED]",
    }
    if redaction_tokens:
        tokens.update(redaction_tokens)

    counts = {"email": 0, "phone": 0, "id": 0, "ip": 0}

    # 1. Email masking
    email_pattern = r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,7}\b"
    emails_found = re.findall(email_pattern, text)
    counts["email"] = len(emails_found)
    text = re.sub(email_pattern, tokens["email"], text)

    # 2. Tightened phone masking:
    # Requires standard phone separators, area codes not starting with 0/1,
    # and strictly excludes DOIs, ISBNs (978/979), ISSNs, and continuous matrix numbers.
    phone_pattern = (
        r"(?<![0-9a-zA-Z/.:])"
        r"(?<!ISBN\s)(?<!ISBN:)(?<!97[89]-)"
        r"(?:\+?1[-.\s])?"
        r"(?:\([2-9]\d{2}\)|[2-9]\d{2})"
        r"[-.\s]"
        r"[2-9]\d{2}"
        r"[-.\s]"
        r"\d{4}"
        r"(?![0-9])"
    )
    phones_found = re.findall(phone_pattern, text)
    counts["phone"] = len(phones_found)
    text = re.sub(phone_pattern, tokens["phone"], text)

    # 3. Tightened ID / SSN / Credit Card masking:
    # Requires valid SSN area/group/serial bounds (001-665, 667-899; excludes 000, 666, 900-999),
    # excludes ISBN/DOI prefixes (e.g. ISBN 981-xx), and requires explicit delimiters for 16-digit cards
    # to avoid false positives on binary matrices [0101101001011010], matrix arrays, and float decimals.
    ssn_subpattern = (
        r"(?<![0-9a-zA-Z/.:])"
        r"(?<!ISBN\s)(?<!ISBN:)(?<!97[89]-)"
        r"(?!000|666|9\d{2})\d{3}"
        r"-(?!00)\d{2}-"
        r"(?!0000)\d{4}"
        r"\b"
    )
    card_subpattern = (
        r"(?<![0-9a-zA-Z/.=\[(-])"
        r"(?:4\d{3}|5[1-5]\d{2}|6011)"
        r"[- ]\d{4}[- ]\d{4}[- ]\d{4}"
        r"(?![0-9\])])"
    )
    id_pattern = f"(?:{ssn_subpattern}|{card_subpattern})"
    ids_found = re.findall(id_pattern, text)
    counts["id"] = len(ids_found)
    text = re.sub(id_pattern, tokens["id"], text)

    # 4. Tightened IPv4 address masking (first octet 1-223 to exclude decimal matrices, ignores software version strings)
    ip_pattern = (
        r"(?<![0-9a-zA-Z_.])"
        r"(?:(?:22[0-3]|2[0-1][0-9]|1[0-9]{2}|[1-9][0-9]?)\.)"
        r"(?:(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9][0-9]?|0)\.){2}"
        r"(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9][0-9]?|0)"
        r"(?![0-9a-zA-Z_.])"
    )
    def ip_repl(m: re.Match) -> str:
        start = max(0, m.start() - 20)
        prefix = text[start:m.start()].lower()
        if any(k in prefix for k in ["version", "v.", "v ", "numpy", "torch", "python", "scipy", "release", "build", "kernel", "libc"]):
            return m.group(0)
        counts["ip"] += 1
        return tokens["ip"]

    text = re.sub(ip_pattern, ip_repl, text)

    return text, counts


DEFAULT_DOMAIN_INDICATORS = {
    # Core Machine Learning & Deep Learning
    "learning", "model", "data", "training", "algorithm", "function", "gradient", "loss",
    "feature", "vector", "matrix", "optimization", "neural", "network", "layer", "parameter",
    "weight", "regression", "classification", "clustering", "tensor", "torch", "numpy", "batch",
    "transformer", "attention", "backpropagation", "perceptron", "supervised", "unsupervised",
    "reinforcement", "epoch", "activation", "softmax", "relu", "embedding", "latent", "regularization",
    # Linear Algebra & Calculus
    "eigenvalue", "eigenvector", "determinant", "decomposition", "subspace", "basis", "dimension",
    "orthogonal", "projection", "singular", "hessian", "jacobian", "derivative", "convex", "concave",
    # Probability & Statistics
    "probability", "distribution", "variance", "covariance", "expectation", "hypothesis", "likelihood",
    "bayesian", "bayes", "prior", "posterior", "estimation", "estimator", "markov", "gaussian",
    "random", "sample", "sampling", "stochastic", "density", "inference", "variable", "deviation",
}


def compute_repetition_ratio(words: List[str], n: int = 3) -> float:
    """Calculate the ratio of tokens contained in repeated n-grams to detect keyword stuffing."""
    if len(words) < n * 2:
        return 0.0

    ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    counts = Counter(ngrams)
    repeated_count = sum(c for ng, c in counts.items() if c > 1)
    total_ngrams = len(ngrams)
    return round(repeated_count / total_ngrams, 4) if total_ngrams > 0 else 0.0


def apply_quality_filters(
    text: str,
    config: Optional[Dict[str, Any]] = None,
    domain_topic: str = "",
    source_id: str = "",
    domain_keywords: Optional[Set[str]] = None,
) -> Tuple[bool, List[str], Dict[str, float]]:
    """Heuristic quality filters: length, keyword stuffing, symbol density, safety, and domain relevance.

    Returns:
        (passed, reasons_for_rejection, calculated_metrics)
    """
    cfg = {
        "min_characters": 80,
        "min_words": 20,
        "max_words": 40000,
        "max_repetition_ratio": 0.35,
        "max_symbol_to_word_ratio": 0.35,
        "min_avg_word_length": 3.0,
        "max_avg_word_length": 15.0,
        "min_domain_relevance": 0.01,
        "unsafe_patterns": [
            r"<script[\s\S]*?>[\s\S]*?<\/script>",
            r"javascript:",
            r"DROP\s+TABLE",
            r"SELECT\s+\*\s+FROM",
            r"UNION\s+SELECT",
            r"rm\s+-rf\s+/",
        ],
    }
    if config:
        cfg.update(config)

    rejection_reasons = []
    char_count = len(text)
    words = re.findall(r"\b\w+\b", text)
    word_count = len(words)

    # 1. Length bounds
    if char_count < cfg["min_characters"]:
        rejection_reasons.append(f"too_short_chars_{char_count}<{cfg['min_characters']}")
    if word_count < cfg["min_words"]:
        rejection_reasons.append(f"too_short_words_{word_count}<{cfg['min_words']}")
    if word_count > cfg["max_words"]:
        rejection_reasons.append(f"too_long_words_{word_count}>{cfg['max_words']}")

    # 2. Average word length & symbol density
    if word_count > 0:
        avg_word_len = sum(len(w) for w in words) / word_count
        symbol_count = len(re.findall(r"[^\w\s.,;:?!'\"()\-]", text))
        symbol_ratio = symbol_count / char_count if char_count > 0 else 0.0
    else:
        avg_word_len = 0.0
        symbol_ratio = 1.0

    if avg_word_len < cfg["min_avg_word_length"] or avg_word_len > cfg["max_avg_word_length"]:
        rejection_reasons.append(f"invalid_avg_word_length_{avg_word_len:.2f}")
    if symbol_ratio > cfg["max_symbol_to_word_ratio"]:
        rejection_reasons.append(f"high_symbol_ratio_{symbol_ratio:.3f}>{cfg['max_symbol_to_word_ratio']}")

    # 3. Repetition & Keyword stuffing
    rep_ratio = compute_repetition_ratio([w.lower() for w in words], n=3)
    if rep_ratio > cfg["max_repetition_ratio"]:
        rejection_reasons.append(f"keyword_stuffed_rep_{rep_ratio:.3f}>{cfg['max_repetition_ratio']}")

    # 4. Safety filter
    for pattern in cfg.get("unsafe_patterns", []):
        if re.search(pattern, text, re.IGNORECASE):
            rejection_reasons.append(f"unsafe_pattern_matched_{pattern[:15]}")
            break

    # 5. Domain relevance check (strictly for domain & code streams)
    is_domain_source = "SRC-DOM" in source_id or "SRC-COD" in source_id
    relevance_score = 1.0
    if is_domain_source and word_count > 0:
        active_indicators = domain_keywords or DEFAULT_DOMAIN_INDICATORS
        domain_hits = sum(1 for w in words if w.lower() in active_indicators)
        relevance_score = domain_hits / word_count
        if relevance_score < cfg["min_domain_relevance"]:
            rejection_reasons.append(f"low_domain_relevance_{relevance_score:.3f}<{cfg['min_domain_relevance']}")

    metrics = {
        "char_count": char_count,
        "word_count": word_count,
        "avg_word_length": round(avg_word_len, 2),
        "symbol_ratio": round(symbol_ratio, 4),
        "repetition_ratio": rep_ratio,
        "domain_relevance": round(relevance_score, 4),
    }

    passed = len(rejection_reasons) == 0
    return passed, rejection_reasons, metrics


def assign_metadata(
    doc: Dict[str, Any],
    taxonomy: Dict[str, Any],
    score_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Assign topic, secondary topics, difficulty level, and composite quality score using taxonomy."""
    text = doc.get("text", "")
    text_lower = text.lower()
    words = re.findall(r"\b\w+\b", text_lower)
    word_count = len(words)

    # 1. Match topics in taxonomy
    topic_scores: Dict[str, int] = {}
    for top_name, top_info in taxonomy.get("topics", {}).items():
        hits = 0
        for kw in top_info.get("keywords", []):
            if kw in text_lower:
                hits += text_lower.count(kw)
        if hits > 0:
            topic_scores[top_name] = hits

    if topic_scores:
        sorted_topics = sorted(topic_scores.items(), key=lambda x: x[1], reverse=True)
        primary_topic = sorted_topics[0][0]
        secondary_topics = [t[0] for t in sorted_topics[1:4]]
    else:
        primary_topic = "general_ml_foundations"
        secondary_topics = []

    # 2. Assess difficulty (introductory, intermediate, advanced)
    math_symbols = len(re.findall(r"[=+\-*/^_{}\\\$∫∑∏√∂∇]", text))
    math_density = math_symbols / len(text) if len(text) > 0 else 0.0
    formula_count = len(re.findall(r"\$|\\begin|\\frac", text))

    if math_density >= 0.045 or formula_count >= 10:
        difficulty = "advanced"
    elif math_density >= 0.015 or formula_count >= 3:
        difficulty = "intermediate"
    else:
        difficulty = "introductory"

    # 3. Calculate composite quality score (0.0 to 1.0)
    weights = {
        "length_weight": 0.20,
        "lexical_diversity_weight": 0.30,
        "symbol_penalty_weight": 0.20,
        "domain_relevance_weight": 0.30,
    }
    if score_weights:
        weights.update(score_weights)

    # Sub-scores
    length_score = min(word_count / 500.0, 1.0) if word_count > 0 else 0.0
    unique_words = len(set(words))
    lexical_diversity = (unique_words / word_count) if word_count > 0 else 0.0
    symbol_score = max(0.0, 1.0 - (math_density * 8.0))
    domain_score = min(len(topic_scores) / 3.0, 1.0)

    quality_score = (
        (length_score * weights["length_weight"])
        + (lexical_diversity * weights["lexical_diversity_weight"])
        + (symbol_score * weights["symbol_penalty_weight"])
        + (domain_score * weights["domain_relevance_weight"])
    )
    quality_score = round(max(0.0, min(1.0, quality_score)), 4)

    # Update document record
    doc_copy = dict(doc)
    doc_copy["topic"] = primary_topic
    doc_copy["secondary_topics"] = secondary_topics
    doc_copy["difficulty"] = difficulty
    doc_copy["quality_score"] = quality_score
    doc_copy["math_density"] = round(math_density, 4)
    doc_copy["approx_tokens"] = max(int(len(text) / 4.2), 1)

    return doc_copy
