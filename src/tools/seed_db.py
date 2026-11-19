"""Database seeding script for course database (Phase 9 / Rule 8).

Creates and seeds SQLite database at data/course_database.db with:
1. curriculum: module breakdown, prerequisites, hours
2. glossary: machine learning and deep learning domain definitions
3. experiments: logged hyperparameter benchmarks and metrics
"""

import sqlite3
from pathlib import Path

# Repo root
repo_root = Path(__file__).resolve().parent.parent.parent
DEFAULT_DB_PATH = repo_root / "data" / "course_database.db"


def init_and_seed_database(db_path: Path = DEFAULT_DB_PATH) -> Path:
    """Create and seed the course database with sample curriculum, glossary, and experiments."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    # If it exists, overwrite to ensure pristine seed state
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # 1. Curriculum Table
    cursor.execute("""
    CREATE TABLE curriculum (
        module_id INTEGER PRIMARY KEY,
        module_code TEXT NOT NULL UNIQUE,
        title TEXT NOT NULL,
        duration_weeks INTEGER NOT NULL,
        topics TEXT NOT NULL,
        prerequisites TEXT
    );
    """)

    curriculum_data = [
        (1, "CS-701", "Mathematical Foundations of Machine Learning", 3, "Linear algebra, matrix factorizations, multivariate calculus, convex optimization", "None"),
        (2, "CS-702", "Classical Supervised & Unsupervised Learning", 3, "Linear regression, logistic regression, SVMs, decision trees, random forests, clustering", "CS-701"),
        (3, "CS-703", "Deep Learning Architectures from Scratch", 4, "Feedforward networks, backpropagation, CNNs, RNNs, Transformers, attention mechanisms", "CS-701, CS-702"),
        (4, "CS-704", "Language Modeling & Tokenization", 3, "BPE, WordPiece, causal masking, autoregressive generation, evaluation metrics", "CS-703"),
        (5, "CS-705", "Retrieval-Augmented Generation & Agentic AI", 3, "Dense retrieval, BM25, hybrid RRF, reranking, ReAct tool execution, safety guardrails", "CS-704"),
    ]
    cursor.executemany("INSERT INTO curriculum VALUES (?, ?, ?, ?, ?, ?)", curriculum_data)

    # 2. Glossary Table
    cursor.execute("""
    CREATE TABLE glossary (
        term_id INTEGER PRIMARY KEY,
        term TEXT NOT NULL UNIQUE,
        category TEXT NOT NULL,
        definition TEXT NOT NULL,
        formula TEXT
    );
    """)

    glossary_data = [
        (1, "Gradient Descent", "Optimization", "An iterative first-order optimization algorithm for finding a local minimum of a differentiable function.", "theta = theta - eta * grad(L)"),
        (2, "Cross-Entropy Loss", "Loss Functions", "A performance measure for classification models whose output is a probability value between 0 and 1.", "L = - sum(y * log(p))"),
        (3, "Backpropagation", "Deep Learning", "An algorithm for computing the gradient of the loss function with respect to the weights of a neural network via the chain rule.", "d(L)/d(w) = d(L)/d(a) * d(a)/d(z) * d(z)/d(w)"),
        (4, "Transformer", "Architectures", "A neural network architecture based solely on attention mechanisms, dispensing with recurrence and convolutions.", "Attention(Q,K,V) = softmax(Q K^T / sqrt(d_k)) V"),
        (5, "Reciprocal Rank Fusion", "Information Retrieval", "A method for combining the rankings of multiple information retrieval systems by summing reciprocal ranks.", "RRF(d) = sum(1 / (k + rank_m(d)))"),
        (6, "Precision", "Metrics", "The proportion of positive identifications that were actually correct.", "TP / (TP + FP)"),
        (7, "Recall", "Metrics", "The proportion of actual positives that were identified correctly.", "TP / (TP + FN)"),
        (8, "F1-Score", "Metrics", "The harmonic mean of precision and recall.", "2 * (Precision * Recall) / (Precision + Recall)"),
        (9, "SwiGLU", "Activations", "A Gated Linear Unit activation function variant utilizing Swish as the gating activation.", "SwiGLU(x) = (x W_gate * sigmoid(x W_gate)) * (x W_up)"),
        (10, "RoPE", "Embeddings", "Rotary Position Embedding that encodes positional information by rotating query and key representations in complex vector space.", "R_Theta * x"),
    ]
    cursor.executemany("INSERT INTO glossary VALUES (?, ?, ?, ?, ?)", glossary_data)

    # 3. Experiments Table
    cursor.execute("""
    CREATE TABLE experiments (
        experiment_id INTEGER PRIMARY KEY,
        name TEXT NOT NULL UNIQUE,
        description TEXT NOT NULL,
        model_size_m REAL NOT NULL,
        tokens_seen_m REAL NOT NULL,
        baseline_metric REAL NOT NULL,
        best_metric REAL NOT NULL,
        status TEXT NOT NULL
    );
    """)

    experiments_data = [
        (1, "Phase 6 Main Run", "Full 42M pretraining run on mixed corpus", 41.95, 8.4, 9.80, 5.12, "completed"),
        (2, "Phase 6 P1 Corpus Ablation", "Domain-only vs mixed corpus comparison", 41.95, 4.2, 9.80, 5.45, "completed"),
        (3, "Phase 6 P2 Architecture Scale", "Compact 25M vs standard 42M parameter comparison", 25.10, 8.4, 9.85, 5.68, "completed"),
        (4, "Phase 6 P3 Tokenizer Vocab", "16k vs 24k BPE vocabulary comparison", 41.95, 8.4, 9.80, 5.12, "completed"),
        (5, "Phase 6 P4 Context Window", "Context 256 vs 512 comparison", 41.95, 8.4, 9.80, 5.24, "completed"),
        (6, "Phase 7 SFT Fine-Tuning", "Supervised fine-tuning for instruction following (M2)", 41.95, 0.5, 9.80, 4.85, "completed"),
        (7, "Phase 8 RAG M3 Pipeline", "Grounded generation with hybrid retrieval and reranker", 41.95, 0.5, 58.19, 59.36, "completed"),
    ]
    cursor.executemany("INSERT INTO experiments VALUES (?, ?, ?, ?, ?, ?, ?, ?)", experiments_data)

    conn.commit()
    conn.close()
    return db_path


if __name__ == "__main__":
    p = init_and_seed_database()
    print(f"✅ Seeded course database at: {p}")
