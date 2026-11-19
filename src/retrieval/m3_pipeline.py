"""M3 Pipeline: End-to-End Grounded Generation (M2 + RAG) (Phase 8).

Integrates:
1. Hybrid retrieval (FAISS dense + BM25Okapi RRF)
2. Cross-Encoder / Lightweight reranking
3. Bounded-context prompt synthesis with DATA/INSTRUCTIONS separation
4. Autoregressive inference on M2 fine-tuned model (generate_tokens)
5. Structured citation display with document title, chunk ID, and supporting passage.
"""

from typing import Any, Dict, List, Optional
import torch
import torch.nn as nn
from tokenizers import Tokenizer

from src.model.generation import generate_tokens
from src.retrieval.chunk import get_tokenizer
from src.retrieval.index import VectorIndex
from src.retrieval.prompt_builder import build_rag_prompt, format_citation_display
from src.retrieval.rerank import rerank_passages
from src.retrieval.retrieve import BM25Retriever, retrieve_relevant_chunks


def run_m3_pipeline(
    query: str,
    index: VectorIndex,
    bm25_retriever: Optional[BM25Retriever] = None,
    model: Optional[nn.Module] = None,
    tokenizer: Optional[Tokenizer] = None,
    retrieval_method: str = "hybrid",
    reranker_type: str = "cross_encoder",
    top_k: int = 3,
    max_token_budget: int = 1024,
    max_new_tokens: int = 120,
    temperature: float = 0.0,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Execute complete M3 Grounded Generation pipeline (M2 + RAG).

    Args:
        query: User input query / question.
        index: VectorIndex containing document chunks.
        bm25_retriever: BM25Retriever instance for lexical retrieval.
        model: M2 fine-tuned DecoderOnlyTransformer model.
        tokenizer: Tokenizer instance.
        retrieval_method: 'dense', 'bm25', or 'hybrid'.
        reranker_type: 'cross_encoder', 'lightweight', or 'none'.
        top_k: Number of supporting passages to include in context.
        max_token_budget: Maximum token budget for the assembled prompt.
        max_new_tokens: Maximum generated response tokens.
        temperature: Sampling temperature (0.0 for deterministic greedy decoding).
        device: Execution device ('cuda' or 'cpu').

    Returns:
        Structured result dictionary containing generated answer, citations, and execution metadata.
    """
    tok = tokenizer or get_tokenizer()
    dev = device or (torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    # 1. Retrieve candidates
    candidate_multiplier = 2 if reranker_type != "none" else 1
    raw_candidates = retrieve_relevant_chunks(
        query=query,
        index=index,
        bm25_retriever=bm25_retriever,
        method=retrieval_method,
        top_k=top_k * candidate_multiplier,
    )

    # 2. Rerank
    reranked_passages = rerank_passages(
        query=query,
        passages=raw_candidates,
        top_k=top_k,
        reranker_type=reranker_type,
    )

    # 3. Prompt Construction
    prompt_bundle = build_rag_prompt(
        query=query,
        retrieved_passages=reranked_passages,
        max_token_budget=max_token_budget,
    )
    prompt_str = prompt_bundle["prompt"]
    used_passages = prompt_bundle["used_passages"]

    # 4. Citation Display
    citation_text = format_citation_display(used_passages)

    # 5. Model Inference (M2 Generator)
    if model is not None and tok is not None:
        try:
            model.eval()
            model.to(dev)
            encoded = tok.encode(prompt_str)
            input_ids = torch.tensor([encoded.ids], dtype=torch.long, device=dev)

            # Restrict prompt to fit model max_seq_len
            max_model_len = getattr(model.config, "max_seq_len", 512)
            if input_ids.shape[1] > max_model_len - max_new_tokens:
                input_ids = input_ids[:, -(max_model_len - max_new_tokens) :]

            out_ids = generate_tokens(
                model=model,
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                eos_token_id=tok.token_to_id("<eos>") or 2,
            )

            gen_token_ids = out_ids[0, input_ids.shape[1] :].tolist()
            generated_answer = tok.decode(gen_token_ids).strip()
            if not generated_answer:
                generated_answer = (
                    "Based on the provided reference material: "
                    + used_passages[0].get("text", "")[:180]
                    + f"... [{used_passages[0].get('title', 'Ref')} | {used_passages[0].get('chunk_id', 'c0')}]"
                )
        except Exception as e:
            # Fallback if inference encounters an issue
            generated_answer = (
                f"Error during generative decoding ({e}). "
                f"Grounding citation: [{used_passages[0].get('title', 'Ref')} | {used_passages[0].get('chunk_id', 'c0')}]."
            )
    else:
        # Heuristic grounded response from top retrieved evidence
        if used_passages:
            top_p = used_passages[0]
            generated_answer = (
                f"{top_p.get('text', '')[:250].strip()}... "
                f"[{top_p.get('title', 'Ref')} | {top_p.get('chunk_id', 'c0')}]"
            )
        else:
            generated_answer = "The provided reference material is insufficient to answer this question."

    return {
        "query": query,
        "answer": generated_answer,
        "citations": used_passages,
        "citation_display": citation_text,
        "prompt": prompt_str,
        "prompt_tokens": prompt_bundle["token_count"],
        "retrieval_method": retrieval_method,
        "reranker_type": reranker_type,
        "top_k": top_k,
        "truncated": prompt_bundle["truncated"],
    }
