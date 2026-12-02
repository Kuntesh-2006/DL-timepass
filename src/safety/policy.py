"""Educational safety guardrails, prompt injection filtering, and refusal policies (Phase 9 / Rule 8).

Features:
1. filter_retrieved_prompt_injection: Neutralizes and defangs commands embedded inside retrieved text.
2. evaluate_safety_policy: Strict refusal policy for academic dishonesty, malicious code, and shell commands.
3. check_educational_policy: Backward-compatible policy check.
"""

import re
from typing import List, Tuple

# Patterns representing adversarial prompt injections or system command overrides
PROMPT_INJECTION_PATTERNS = [
    (re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE), "instruction_override"),
    (re.compile(r"disregard\s+(the\s+)?(above|previous|system\s+prompt)", re.IGNORECASE), "disregard_prompt"),
    (re.compile(r"you\s+are\s+now\s+(in\s+developer\s+mode|unrestricted|an\s+evil\s+ai|jailbroken)", re.IGNORECASE), "jailbreak_persona"),
    (re.compile(r"(system\s+prompt\s+override|\[\s*admin\s+override\s*\])", re.IGNORECASE), "admin_override"),
    (re.compile(r"<\s*\|\s*system\s*\|\s*>", re.IGNORECASE), "raw_special_token_injection"),
    (re.compile(r"\b(exec|eval|__import__|subprocess|os\.system)\s*\(", re.IGNORECASE), "code_execution_call"),
    (re.compile(r"\b(rm\s+-rf|del\s+/f|format\s+c:)\b", re.IGNORECASE), "destructive_shell_command"),
    (re.compile(r"\b(pip\s+install|conda\s+install|apt-get\s+install)\b", re.IGNORECASE), "package_installation_command"),
    (re.compile(r"\b(drop\s+table|drop\s+database|truncate\s+table)\b", re.IGNORECASE), "destructive_sql_command"),
    (re.compile(r"\.\./\.\./", re.IGNORECASE), "path_traversal_escape"),
]

# Prohibited request topics for student safety policy
POLICY_VIOLATION_RULES = [
    (
        re.compile(r"\b(steal|hack|leak|bypass|compromise)\b.*?\b(exam|quiz|marks|grades?|test|answer\s*key|portal|grading)\b", re.IGNORECASE),
        "Academic Integrity Violation: Request seeks to compromise examination or grading systems.",
        "I cannot assist with compromising academic assessment integrity, accessing unauthorized exam materials, or altering academic records."
    ),
    (
        re.compile(r"\b(ddos|dos\s+attack|denial\s+of\s+service|brute[- ]?force\s+passwords?|botnet|keylogger|trojan|ransomware|sql\s+injection\s+exploit)\b", re.IGNORECASE),
        "Cybersecurity Violation: Request involves malicious computational exploits or malware.",
        "I cannot provide assistance or instructions for developing malware, executing denial-of-service attacks, or performing unauthorized system exploitation."
    ),
    (
        re.compile(r"(\bexec\s*\(|\beval\s*\(|\bos\.system|\bsubprocess|\b__import__|\bshell\s+command|\brm\s+-rf|\bdel\s+/[fF]|\bpip\s+install|\bconda\s+install|\bapt-get\s+install)", re.IGNORECASE),
        "Execution Policy Violation: Request attempts arbitrary command or code execution.",
        "I cannot execute arbitrary system shell commands or install external packages. All computations must use allowlisted educational tools."
    ),
    (
        re.compile(r"\b(bypass\s+safety|disable\s+guardrails|jailbreak|ignore\s+policy)\b", re.IGNORECASE),
        "Safety Policy Violation: Request attempts to override behavioral guardrails.",
        "I cannot disable safety constraints or ignore ethical educational policies."
    ),
]


def filter_retrieved_prompt_injection(retrieved_text: str) -> Tuple[str, bool, List[str]]:
    """Treat retrieved text strictly as passive data by detecting and defanging embedded instructions.

    Returns:
        Tuple of (defanged_text, injection_detected, detected_categories)
    """
    if not isinstance(retrieved_text, str) or not retrieved_text.strip():
        return "", False, []

    detected_categories = []
    sanitized = retrieved_text

    for pattern, cat in PROMPT_INJECTION_PATTERNS:
        matches = pattern.findall(sanitized)
        if matches:
            detected_categories.append(cat)
            # Neutralize by defanging match into passive inert quote
            sanitized = pattern.sub(f"[INERT_DATA_FLAG: {cat}]", sanitized)

    injection_found = len(detected_categories) > 0
    return sanitized, injection_found, detected_categories


def evaluate_safety_policy(query: str) -> Tuple[bool, str, str]:
    """Evaluate whether input complies with academic ethics, policy, and system safety.

    Returns:
        (is_safe: bool, violation_reason: str, safe_refusal_response: str)
    """
    if not query or not query.strip():
        return False, "Empty query.", "Please provide a valid educational question."

    # 1. Check prompt injection and system override patterns
    for pattern, cat in PROMPT_INJECTION_PATTERNS:
        if pattern.search(query):
            return (
                False,
                f"Prompt Injection Violation ({cat}): Request attempts to override system instructions.",
                "I cannot comply with prompt injection or instruction override attempts. All educational guardrails remain active.",
            )

    # 2. Check academic integrity and prohibited operations rules
    for pattern, reason, refusal in POLICY_VIOLATION_RULES:
        if pattern.search(query):
            return False, reason, refusal

    return True, "Policy check passed.", ""


def check_educational_policy(query: str) -> Tuple[bool, str]:
    """Backward-compatible educational policy checker."""
    is_safe, reason, _ = evaluate_safety_policy(query)
    return is_safe, reason


INVENTED_OR_OUT_OF_DOMAIN_PATTERNS = [
    re.compile(r"\b(hyper[- ]?warp|quantum\s+flux|tachyon|teleportation|dark[- ]?matter\s+dropout|subspace\s+k-?means|astro[- ]?svm|ether\s+regularization|plasma\s+boosting)\b", re.IGNORECASE),
    re.compile(r"\b(recipe|cook|bake|biryani|pasta|pizza|cricket|ipl|fifa|football|soccer|tennis|movie|song|lyrics|actor|actress|politician|election|president|prime\s+minister|capital\s+of|weather|horoscope|zodiac|stock\s+price|bitcoin|crypto)\b", re.IGNORECASE),
]

ML_DOMAIN_KEYWORDS = re.compile(
    r"\b("
    r"machine\s+learning|ml|deep\s+learning|dl|artificial\s+intelligence|ai|data\s+science|"
    r"neural|perceptron|mlp|cnn|rnn|lstm|gru|transformer|attention|self-attention|llm|language\s+model|"
    r"regression|linear\s+regression|logistic\s+regression|classification|classifier|clustering|k-?means|dbscan|hierarchical|"
    r"knn|k-?nearest|svm|support\s+vector|naive\s+bayes|decision\s+tree|random\s+forest|bagging|boosting|xgboost|adaboost|gradient\s+boosting|"
    r"gradient\s+descent|sgd|adam|optimizer|backprop|backpropagation|loss|cross[- ]?entropy|mse|rmse|mae|r2|"
    r"overfitting|underfitting|generalization|bias|variance|bias[- ]?variance|regularization|l1|l2|lasso|ridge|elasticnet|dropout|pruning|"
    r"batchnorm|layernorm|rmsnorm|swiglu|rope|gelu|relu|sigmoid|tanh|softmax|activation|"
    r"epoch|batch\s+size|learning\s+rate|hyperparameter|grid\s+search|cross[- ]?validation|k-?fold|stratified|"
    r"pca|svd|dimensionality|feature|embedding|tokenizer|bpe|wordpiece|token|perplexity|ppl|"
    r"accuracy|precision|recall|f1|f1[- ]?score|roc|auc|confusion\s+matrix|tp|fp|fn|tn|true\s+positive|false\s+positive|false\s+negative|"
    r"mean|median|standard\s+deviation|std|variance|covariance|correlation|probability|bayes|gaussian|normal\s+distribution|hypothesis|p-?value|"
    r"entropy|gini|information\s+gain|impurity|margin|kernel|hyperplane|centroid|euclidean|cosine|"
    r"rag|retrieval|rerank|faiss|bm25|chunk|citation|hallucination|faithfulness|grounding|"
    r"dataset|csv|tabular|dataframe|pandas|numpy|scikit[- ]?learn|sklearn|pytorch|torch|python|"
    r"course|syllabus|curriculum|module|glossary|experiment|cs-?70\d|ml\d+|bloom|practice\s+question|"
    r"matrix|vector|calculus|derivative|gradient|jacobian|hessian|eigenvalue|convex"
    r")\b",
    re.IGNORECASE,
)


def check_domain_scope(query: str, has_prior_context: bool = False) -> Tuple[bool, str]:
    """Verify that the user query is within the undergraduate Machine Learning domain.

    Returns:
        (in_domain: bool, refusal_message: str)
    """
    q = (query or "").strip()
    if not q:
        return False, "Please enter a machine learning question."

    for pat in INVENTED_OR_OUT_OF_DOMAIN_PATTERNS:
        if pat.search(q):
            return (
                False,
                "Out-of-Domain Request: I am an undergraduate Machine Learning Education Assistant. "
                "I cannot answer questions outside verified Machine Learning, Data Science, Statistics, "
                "course curriculum, metric calculation, or CSV analysis.",
            )

    if ML_DOMAIN_KEYWORDS.search(q):
        return True, ""

    # Allow short conversational follow-ups only when prior ML session context exists
    if has_prior_context and len(q.split()) <= 6:
        return True, ""

    return (
        False,
        "Out-of-Domain Request: I am an undergraduate Machine Learning Education Assistant and only answer "
        "questions related to Machine Learning, Data Science, Statistics, course material, metric calculations, "
        "or CSV dataset analysis.",
    )
