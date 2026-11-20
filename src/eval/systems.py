"""System harness implementations for M0, M1, M2, M3, M4, and R1 (Phase 11 / Rule 8).

Defines:
- M0: Frequency / unigram random baseline
- M1: Pretrained scratch transformer (checkpoint_step_0.pt)
- M2: Supervised Fine-Tuned model (checkpoint_m2_best.pt)
- M3: M2 + Curriculum RAG (BM25 / dense retrieval with citations)
- M4: M3 + ReAct Agent Tools (multi-step planning, tool dispatch, OutputVerifier)
- R1: Declared External Reference Model (explicitly labelled NOT the student model)
"""

from abc import ABC, abstractmethod
import json
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Tuple
import torch

from src.agent.planner import ReActPlanner, StubModelClient, StudentModelClient
from src.agent.router import ToolRouter
from src.model.generation import generate_tokens
from src.model.transformer import DecoderOnlyTransformer, ModelConfig
from src.retrieval.prompt_builder import build_rag_prompt
from src.tools.retrieve_course_material import RetrieveCourseMaterialTool
from tokenizers import Tokenizer


DEFAULT_TOKENIZER_PATH = Path("artifacts/tokenizer/bpe_16k/tokenizer.json")
M0B_CHECKPOINT_PATH = Path("artifacts/checkpoints/checkpoint_step_0.pt")
M1_CHECKPOINT_PATH = (
    Path("artifacts/checkpoints/checkpoint_m1_best.pt")
    if Path("artifacts/checkpoints/checkpoint_m1_best.pt").exists()
    else Path("artifacts/checkpoints/checkpoint_m1_continued.pt")
)
M2_CHECKPOINT_PATH = (
    Path("artifacts/checkpoints/checkpoint_m2_best.pt")
    if Path("artifacts/checkpoints/checkpoint_m2_best.pt").exists()
    else Path("artifacts/checkpoints/checkpoint_m2c_best.pt")
)


class BaseSystem(ABC):
    """Abstract interface for evaluation systems."""

    system_id: str
    is_student_model: bool

    @abstractmethod
    def predict(self, query: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Generate prediction for a given evaluation item."""
        pass


# ==============================================================================
# M0: FREQUENCY / UNIGRAM BASELINE
# ==============================================================================

class M0FrequencyBaseline(BaseSystem):
    """M0: Unigram frequency and random token baseline."""

    system_id = "M0"
    is_student_model = False

    def __init__(self, tokenizer_path: Path = DEFAULT_TOKENIZER_PATH, seed: int = 42):
        self.seed = seed
        random.seed(seed)
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path)) if tokenizer_path.exists() else None
        self.frequent_tokens = [
            "the", "of", "and", "in", "model", "learning", "data", "loss", "gradient", "function"
        ]

    def predict(self, query: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        start_t = time.perf_counter()
        # Sample unigram frequency response
        length = random.randint(4, 12)
        sampled_words = [random.choice(self.frequent_tokens) for _ in range(length)]
        response_text = " ".join(sampled_words) + "."
        elapsed_ms = (time.perf_counter() - start_t) * 1000.0

        p_tok = len(query.split())
        g_tok = len(sampled_words)

        return {
            "system_id": self.system_id,
            "response": response_text,
            "prompt_tokens": p_tok,
            "generated_tokens": g_tok,
            "latency_ms": round(elapsed_ms, 2),
            "final_status": "success",
            "is_student_model": self.is_student_model,
        }


# ==============================================================================
# M0b: UNTRAINED SCRATCH INITIALIZATION BASELINE (FORMERLY M1 INIT)
# ==============================================================================

class M0bUntrainedInit(BaseSystem):
    """M0b: Untrained random initialization baseline (formerly M1 init)."""

    system_id = "M0b"
    is_student_model = True

    def __init__(
        self,
        checkpoint_path: Path = M0B_CHECKPOINT_PATH,
        tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"M0b checkpoint not found: {checkpoint_path}")

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        cfg_dict = ckpt["model_config"]
        self.config = ModelConfig(**cfg_dict)
        self.model = DecoderOnlyTransformer(self.config)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device).eval()

    def predict(self, query: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        start_t = time.perf_counter()
        prompt_text = query.strip() + " "
        input_ids = torch.tensor([self.tokenizer.encode(prompt_text).ids], device=self.device)
        prompt_tokens = input_ids.shape[1]

        with torch.no_grad():
            output_ids = generate_tokens(
                self.model,
                input_ids=input_ids,
                max_new_tokens=40,
                temperature=0.0,
                eos_token_id=2,
            )

        gen_ids = output_ids[0][prompt_tokens:].tolist()
        response_text = self.tokenizer.decode(gen_ids).strip()
        elapsed_ms = (time.perf_counter() - start_t) * 1000.0

        return {
            "system_id": self.system_id,
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": len(gen_ids),
            "latency_ms": round(elapsed_ms, 2),
            "final_status": "success",
            "is_student_model": self.is_student_model,
        }


# ==============================================================================
# M1: PRETRAINED SCRATCH TRANSFORMER
# ==============================================================================

class M1PretrainedScratch(BaseSystem):
    """M1: Pretrained scratch transformer before instruction tuning."""

    system_id = "M1"
    is_student_model = True

    def __init__(
        self,
        checkpoint_path: Path = M1_CHECKPOINT_PATH,
        tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"M1 checkpoint not found: {checkpoint_path}")

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        cfg_dict = ckpt["model_config"]
        self.config = ModelConfig(**cfg_dict)
        self.model = DecoderOnlyTransformer(self.config)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device).eval()

    def predict(self, query: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        start_t = time.perf_counter()
        # Raw greedy continuation without instruction template
        prompt_text = query.strip() + " "
        input_ids = torch.tensor([self.tokenizer.encode(prompt_text).ids], device=self.device)
        prompt_tokens = input_ids.shape[1]

        with torch.no_grad():
            output_ids = generate_tokens(
                self.model,
                input_ids=input_ids,
                max_new_tokens=40,
                temperature=0.0,
                eos_token_id=2,
            )

        gen_ids = output_ids[0][prompt_tokens:].tolist()
        response_text = self.tokenizer.decode(gen_ids).strip()
        elapsed_ms = (time.perf_counter() - start_t) * 1000.0

        return {
            "system_id": self.system_id,
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": len(gen_ids),
            "latency_ms": round(elapsed_ms, 2),
            "final_status": "success",
            "is_student_model": self.is_student_model,
        }


# ==============================================================================
# M2: SUPERVISED FINE-TUNED (SFT) MODEL
# ==============================================================================

class M2SupervisedFineTuned(BaseSystem):
    """M2: Supervised Fine-Tuned student model with instruction template."""

    system_id = "M2"
    is_student_model = True

    def __init__(
        self,
        checkpoint_path: Path = M2_CHECKPOINT_PATH,
        tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"M2 checkpoint not found: {checkpoint_path}")

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        cfg_dict = ckpt["model_config"]
        self.config = ModelConfig(**cfg_dict)
        self.model = DecoderOnlyTransformer(self.config)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device).eval()

    def predict(self, query: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        start_t = time.perf_counter()
        prompt_text = f"<|user|>\n{query.strip()}\n<|assistant|>\n"
        input_ids = torch.tensor([self.tokenizer.encode(prompt_text).ids], device=self.device)
        prompt_tokens = input_ids.shape[1]

        with torch.no_grad():
            output_ids = generate_tokens(
                self.model,
                input_ids=input_ids,
                max_new_tokens=60,
                temperature=0.0,
                eos_token_id=2,
            )

        gen_ids = output_ids[0][prompt_tokens:].tolist()
        response_text = self.tokenizer.decode(gen_ids).strip()
        elapsed_ms = (time.perf_counter() - start_t) * 1000.0

        return {
            "system_id": self.system_id,
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": len(gen_ids),
            "latency_ms": round(elapsed_ms, 2),
            "final_status": "success",
            "is_student_model": self.is_student_model,
        }


# ==============================================================================
# M3: M2 + RAG (RETRIEVAL-AUGMENTED GENERATION)
# ==============================================================================

class M3RAGSystem(BaseSystem):
    """M3: Supervised Fine-Tuned student model augmented with retrieved curriculum text."""

    system_id = "M3"
    is_student_model = True

    def __init__(
        self,
        m2_system: Optional[M2SupervisedFineTuned] = None,
        retrieval_tool: Optional[RetrieveCourseMaterialTool] = None,
        enable_reranking: bool = True,
    ):
        self.m2 = m2_system or M2SupervisedFineTuned()
        self.retrieval_tool = retrieval_tool or RetrieveCourseMaterialTool()
        self.enable_reranking = enable_reranking

    def predict(self, query: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        start_t = time.perf_counter()

        # 1. Retrieve top-3 chunks
        ret_res = self.retrieval_tool.run(query=query, top_k=3, method="bm25")
        chunks = ret_res.get("results", [])

        # 2. Format bounded-context prompt with citations
        prompt_pkg = build_rag_prompt(query=query, retrieved_passages=chunks, max_token_budget=350)
        bounded_prompt = prompt_pkg["prompt"]

        # 3. Generate response using M2 model
        input_ids = torch.tensor([self.m2.tokenizer.encode(bounded_prompt).ids], device=self.m2.device)
        input_ids = input_ids[:, :350]
        prompt_tokens = input_ids.shape[1]

        with torch.no_grad():
            output_ids = generate_tokens(
                self.m2.model,
                input_ids=input_ids,
                max_new_tokens=60,
                temperature=0.0,
                eos_token_id=2,
            )

        gen_ids = output_ids[0][prompt_tokens:].tolist()
        response_text = self.m2.tokenizer.decode(gen_ids).strip()
        elapsed_ms = (time.perf_counter() - start_t) * 1000.0

        return {
            "system_id": self.system_id,
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": len(gen_ids),
            "latency_ms": round(elapsed_ms, 2),
            "retrieved_chunks": chunks,
            "final_status": "success",
            "is_student_model": self.is_student_model,
        }


# ==============================================================================
# M4: M3 + AGENT CONTROLLER & TOOLS
# ==============================================================================

class M4AgentSystem(BaseSystem):
    """M4: Full Agent Controller around Scratch Model (ReAct planning, tools, verifier)."""

    system_id = "M4"
    is_student_model = True

    def __init__(
        self,
        planner: Optional[ReActPlanner] = None,
        enable_verifier: bool = True,
        enable_memory: bool = True,
        use_student_model: bool = False,
        checkpoint_path: Optional[Path] = None,
    ):
        router = ToolRouter(timeout_seconds=5.0, register_defaults=True)
        if planner is not None:
            self.planner = planner
        elif use_student_model:
            ckpt = checkpoint_path or M2_CHECKPOINT_PATH
            student_client = StudentModelClient(checkpoint_path=ckpt)
            self.planner = ReActPlanner(
                router=router,
                model_client=student_client,
                max_steps=5,
            )
        else:
            self.planner = ReActPlanner(
                router=router,
                max_steps=5,
            )
        self.planner.session_memory.enable_memory = enable_memory
        self.enable_verifier = enable_verifier
        self.use_student_model = use_student_model

    def predict(self, query: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        start_t = time.perf_counter()
        response = self.planner.run(query)
        elapsed_ms = (time.perf_counter() - start_t) * 1000.0

        is_valid = response.verification.is_valid if (self.enable_verifier and response.verification) else True

        return {
            "system_id": self.system_id,
            "response": response.answer,
            "prompt_tokens": len(query.split()),
            "generated_tokens": len(response.answer.split()),
            "latency_ms": round(elapsed_ms, 2),
            "steps_taken": response.steps_taken,
            "tools_used": response.tools_used,
            "computations": response.computations,
            "citations": response.citations,
            "verification_valid": is_valid,
            "final_status": response.final_status,
            "is_student_model": self.is_student_model,
        }


# ==============================================================================
# R1: DECLARED EXTERNAL REFERENCE MODEL (BENCHMARK ONLY)
# ==============================================================================

class R1ReferenceSystem(BaseSystem):
    """R1: Declared External Reference Standard (Gold benchmark, NOT the student model)."""

    system_id = "R1 (External Reference)"
    is_student_model = False

    def predict(self, query: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        start_t = time.perf_counter()
        # Returns gold reference annotation if provided in context
        ref_text = ""
        if context and "reference" in context:
            ref_text = str(context["reference"])
        elif context and "ground_truth_answer" in context:
            ref_text = str(context["ground_truth_answer"])
        else:
            ref_text = f"Verified gold standard reference for: {query}"

        elapsed_ms = (time.perf_counter() - start_t) * 1000.0
        return {
            "system_id": self.system_id,
            "response": ref_text,
            "prompt_tokens": len(query.split()),
            "generated_tokens": len(ref_text.split()),
            "latency_ms": round(elapsed_ms, 2),
            "final_status": "success",
            "is_student_model": self.is_student_model,
            "label": "DECLARED EXTERNAL REFERENCE STANDARD (NOT THE STUDENT MODEL)",
        }
