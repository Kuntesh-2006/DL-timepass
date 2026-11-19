"""RAG Prompt Construction and Citation Display Module (Phase 8).

Implements:
1. Bounded-context prompt builder enforcing strict token budgets.
2. Clear separation of DATA (retrieved text) from INSTRUCTIONS.
3. Mandatory citation format: `[title | chunk_id]`.
4. Explicit instruction to state that material is insufficient when evidence is missing.
5. Structured citation display: Document title, chunk ID, and supporting passage.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional
from tokenizers import Tokenizer

from src.retrieval.chunk import get_tokenizer

SYSTEM_INSTRUCTION = (
    "You are an expert AI educational assistant. Answer the user's question accurately "
    "using ONLY the provided reference DATA context below.\n\n"
    "RULES:\n"
    "1. Every factual statement or claim must be directly grounded in the provided DATA.\n"
    "2. Every claim must cite its exact source in the format: `[title | chunk_id]`.\n"
    "3. If the provided reference material does NOT contain sufficient evidence to answer "
    "the question, you must explicitly state: 'The provided reference material is insufficient "
    "to answer this question.' Do not invent, extrapolate, or fabricate information."
)


def build_rag_prompt(
    query: str,
    retrieved_passages: List[Dict[str, Any]],
    max_token_budget: int = 1024,
    system_text: str = SYSTEM_INSTRUCTION,
) -> Dict[str, Any]:
    """Construct a bounded-context prompt strictly separating INSTRUCTIONS from DATA.

    Args:
        query: The user's input question.
        retrieved_passages: Ranked list of retrieved passage dicts.
        max_token_budget: Maximum allowed tokens for the entire assembled prompt.
        system_text: Base system instructions.

    Returns:
        Dict containing:
            - "prompt": Formatted prompt string.
            - "token_count": Exact token count.
            - "used_passages": List of passages that fit within the token budget.
            - "truncated": Whether any passage was omitted due to budget limits.
    """
    tok = get_tokenizer()

    instructions_header = f"<|system|>\n### INSTRUCTIONS:\n{system_text}<eos>\n"
    query_block = f"<|user|>\n### USER QUESTION:\n{query.strip()}<eos>\n<|assistant|>\n### ANSWER:\n"

    # Base prompt tokens without DATA
    base_text = instructions_header + query_block
    base_tokens = len(tok.encode(base_text).ids) if tok is not None else len(base_text.split())

    avail_budget = max(max_token_budget - base_tokens - 16, 64)

    used_passages: List[Dict[str, Any]] = []
    data_sections: List[str] = []
    current_tokens = 0
    truncated = False

    for idx, p in enumerate(retrieved_passages, start=1):
        title = p.get("title", "Reference Document")
        cid = p.get("chunk_id", f"chunk_{idx}")
        section = p.get("section", "General")
        text = p.get("text", "").strip()

        passage_str = (
            f"---\n"
            f"[Passage {idx}]\n"
            f"Source: [{title} | {cid}]\n"
            f"Section: {section}\n"
            f"Content:\n{text}\n"
        )

        p_tokens = len(tok.encode(passage_str).ids) if tok is not None else len(passage_str.split())

        if current_tokens + p_tokens <= avail_budget:
            data_sections.append(passage_str)
            used_passages.append(p)
            current_tokens += p_tokens
        else:
            remaining_avail = avail_budget - current_tokens
            if remaining_avail >= 80:
                # Trim passage text to fit remainder of token budget
                max_words = max(remaining_avail - 40, 20)
                trimmed_words = text.split()[:max_words]
                trimmed_text = " ".join(trimmed_words) + "..."
                trimmed_passage_str = (
                    f"---\n"
                    f"[Passage {idx}]\n"
                    f"Source: [{title} | {cid}]\n"
                    f"Section: {section}\n"
                    f"Content:\n{trimmed_text}\n"
                )
                data_sections.append(trimmed_passage_str)
                p_copy = dict(p)
                p_copy["text"] = trimmed_text
                used_passages.append(p_copy)
            truncated = True
            break

    if data_sections:
        data_block = "### REFERENCE DATA:\n" + "\n".join(data_sections) + "---\n\n"
    else:
        data_block = "### REFERENCE DATA:\n(No relevant passages available)\n---\n\n"

    final_prompt = (
        f"<|system|>\n"
        f"### INSTRUCTIONS:\n"
        f"{system_text}\n\n"
        f"{data_block}<eos>\n"
        f"<|user|>\n"
        f"### USER QUESTION:\n"
        f"{query.strip()}<eos>\n"
        f"<|assistant|>\n"
        f"### ANSWER:\n"
    )

    final_tokens = len(tok.encode(final_prompt).ids) if tok is not None else len(final_prompt.split())

    return {
        "prompt": final_prompt,
        "token_count": final_tokens,
        "used_passages": used_passages,
        "total_candidates": len(retrieved_passages),
        "truncated": truncated,
    }


def format_citation_display(passages: List[Dict[str, Any]]) -> str:
    """Format retrieved supporting citations for human inspection and UI display.

    Displays:
    - Document Title
    - Chunk ID
    - Supporting Passage excerpt
    """
    if not passages:
        return "*(No supporting citations retrieved)*"

    lines = ["### 📚 Supporting Reference Citations:"]
    for idx, p in enumerate(passages, start=1):
        title = p.get("title", "Untitled Document")
        cid = p.get("chunk_id", f"chunk_{idx}")
        section = p.get("section", "General")
        license_str = p.get("license", "Open")
        score = p.get("rerank_score", p.get("score", 0.0))
        text = p.get("text", "").strip()

        # Display first 200 chars as excerpt
        excerpt = text[:220] + "..." if len(text) > 220 else text

        lines.append(
            f"\n**[{idx}] [{title} | `{cid}`]**  \n"
            f"- **Section:** {section} | **License:** {license_str} | **Relevance Score:** `{score:.4f}`  \n"
            f"- **Supporting Passage:**  \n"
            f"  > \"{excerpt}\""
        )

    return "\n".join(lines)
