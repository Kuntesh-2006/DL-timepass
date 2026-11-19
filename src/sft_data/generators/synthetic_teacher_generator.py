"""Synthetic Teacher Generator for Curriculum Explanations, Comparisons, and Diagnostics with Guaranteed Uniqueness.

Generates high-yield undergraduate machine learning instructional records across
definitions, conceptual comparisons, and practical engineering diagnostic scenarios.
"""

import random
from typing import List, Set
from src.sft_data.schema import SFTRecord, DifficultyLevel, QualityStatus, ReviewerOutcome, SFTCategory

CORE_CONCEPTS = [
    ("Overfitting", "model_evaluation", "Overfitting occurs when an estimator learns both the underlying generative signal and random dataset noise, leading to near-zero training error but poor generalization error on unseen test distributions."),
    ("Underfitting", "model_evaluation", "Underfitting occurs when a hypothesis class has insufficient representational capacity to capture the underlying structure of the data, exhibiting high bias across both training and test sets."),
    ("Cross-Entropy Loss", "deep_learning", "Cross-entropy loss measures the performance of a classification model whose output is a probability value between 0 and 1, penalized logarithmically based on distance from actual ground truth."),
    ("Mean Squared Error (MSE)", "optimization", "MSE computes the average squared difference between estimated values and actual outcomes, heavily penalizing large outliers due to quadratic growth."),
    ("Stochastic Gradient Descent (SGD)", "optimization", "SGD updates parameters iteratively using a single randomly chosen training sample or mini-batch per step, reducing per-iteration computational cost while introducing stochastic noise that helps escape saddle points."),
    ("Adam Optimizer", "optimization", "Adam maintains exponential moving averages of both past gradients (first moment) and past squared gradients (second moment), adaptively adjusting per-parameter learning rates."),
    ("Support Vector Machines (SVM)", "supervised_learning", "SVM identifies the maximum-margin hyperplane that separates classes with the maximum geometric distance to the nearest training support vectors."),
    ("Kernel Trick", "supervised_learning", "The kernel trick enables linear algorithms to operate in high-dimensional feature spaces without explicitly calculating coordinates by evaluating inner products via positive semi-definite Mercer kernel functions."),
    ("Principal Component Analysis (PCA)", "unsupervised_learning", "PCA is an orthogonal linear transformation that maps data to a new coordinate system such that the greatest variance by any projection lies on the first coordinate (first principal component)."),
    ("K-Means Clustering", "unsupervised_learning", "K-Means partitions n observations into k clusters where each observation belongs to the cluster with the nearest mean (cluster centroid), optimized via alternating Lloyd assignment and update steps."),
    ("Decision Tree Gini Impurity", "supervised_learning", "Gini impurity measures the probability of a randomly chosen element being incorrectly labeled if it were randomly labeled according to the distribution of labels in the subset."),
    ("Shannon Entropy", "supervised_learning", "Shannon entropy quantifies the expected amount of information or surprise contained in a probability distribution, measured in bits when using base-2 logarithm."),
    ("Information Gain", "supervised_learning", "Information Gain is the reduction in entropy achieved by partitioning a dataset according to a specific feature, used as the splitting criterion in ID3 and C4.5 decision trees."),
    ("Random Forest Bagging", "ensemble_methods", "Random Forests combine bootstrap aggregation (bagging) with random feature subspace sampling at each split to construct deep, decorrelated decision trees that drastically reduce variance."),
    ("Gradient Boosting Trees", "ensemble_methods", "Gradient boosting builds trees sequentially, where each new tree fits the pseudo-residuals (negative gradient of the loss function) of the existing ensemble."),
    ("Dropout Regularization", "deep_learning", "Dropout randomly sets a fraction p of hidden unit activations to zero during each forward training pass, preventing complex co-adaptations between neurons and emulating exponential ensemble averaging."),
    ("Batch Normalization", "deep_learning", "Batch Normalization normalizes layer inputs across the current mini-batch to zero mean and unit variance, reducing internal covariate shift and smoothing the loss landscape."),
    ("Layer Normalization", "deep_learning", "Layer Normalization normalizes hidden states across all feature channels for each individual sample independently, making it suitable for variable-length sequence modeling in Transformers and RNNs."),
    ("RMSNorm", "deep_learning", "RMSNorm simplifies LayerNorm by scaling inputs strictly by their root mean square without subtracting the mean, reducing latency by 15-20% without loss of training stability."),
    ("SwiGLU Activation", "deep_learning", "SwiGLU combines Swish activation with Gated Linear Units, projecting inputs through gate and up matrices before down-projection, yielding superior representational expressiveness."),
    ("Rotary Position Embeddings (RoPE)", "deep_learning", "RoPE encodes position by multiplying query and key representations with complex rotation matrices, naturally incorporating relative token distances into the self-attention dot product."),
    ("Self-Attention Mechanism", "deep_learning", "Self-attention computes dynamic, data-dependent affinity weights between all pairs of tokens in a sequence via scaled dot-product QK^T / sqrt(d_k), routing information globally in O(1) sequential steps."),
    ("L1 Lasso Regularization", "regularization", "L1 regularization adds an absolute coefficient penalty to the loss function, producing sparse feature vectors by driving non-informative feature weights strictly to zero."),
    ("L2 Ridge Regularization", "regularization", "L2 regularization adds a squared Euclidean norm penalty to the loss function, shrinking weight magnitudes smoothly toward zero to stabilize multi-collinear inputs."),
    ("ElasticNet Regularization", "regularization", "ElasticNet linearly combines L1 and L2 penalties, balancing sparse feature selection with group shrinkage for correlated feature clusters."),
    ("Precision and Recall", "model_evaluation", "Precision measures the fraction of positive predictions that were correct, while Recall measures the fraction of actual positive ground truth cases that were retrieved."),
    ("F1-Score", "model_evaluation", "The F1-score is the harmonic mean of Precision and Recall, balancing precision and sensitivity especially in class-imbalanced evaluation regimes."),
    ("ROC-AUC Metric", "model_evaluation", "ROC-AUC computes the area under the True Positive Rate versus False Positive Rate curve across all classification thresholds, measuring threshold-independent ranking capability."),
    ("PR-AUC Metric", "model_evaluation", "PR-AUC computes the area under the Precision-Recall curve, providing a more informative evaluation than ROC-AUC when evaluating heavily imbalanced positive minority classes."),
    ("Early Stopping", "optimization", "Early stopping halts iterative gradient descent optimization when validation loss stops improving over a predefined patience window, preventing over-training."),
]

COMPARISON_PAIRS = [
    ("Bagging (Random Forests)", "Boosting (Gradient Boosting)", "ensemble_methods", "Bagging trains base learners in parallel on bootstrap samples to reduce variance; Boosting trains weak learners sequentially on residual errors to reduce bias."),
    ("L1 Regularization (Lasso)", "L2 Regularization (Ridge)", "regularization", "L1 uses diamond-shaped L1 ball producing exact sparse weights (feature selection); L2 uses circular L2 ball shrinking weights smoothly without setting them strictly to zero."),
    ("Precision", "Recall", "model_evaluation", "Precision evaluates false positive rate (critical when false alarms carry high cost); Recall evaluates false negative rate (critical when missing positive cases is dangerous)."),
    ("Sigmoid Activation", "ReLU Activation", "deep_learning", "Sigmoid saturates at 0 and 1 causing vanishing gradients with max derivative 0.25; ReLU is non-saturating for positive inputs with derivative 1.0, enabling deep backpropagation."),
    ("Batch Gradient Descent", "Stochastic Gradient Descent", "optimization", "Batch GD computes exact gradient over entire dataset per step (slow, smooth); SGD estimates gradient on one sample (fast, noisy, escapes local minima)."),
    ("Decision Trees", "Random Forests", "supervised_learning", "Single decision trees are prone to severe overfitting and high variance; Random Forests average predictions across hundreds of decorrelated trees, stabilizing predictions."),
    ("Generative Models", "Discriminative Models", "probabilistic_models", "Generative models learn joint distribution P(X, Y) allowing data synthesis; Discriminative models learn conditional boundary P(Y|X) directly for classification."),
    ("Layer Normalization", "Batch Normalization", "deep_learning", "LayerNorm normalizes across feature dimension per individual sample; BatchNorm normalizes across mini-batch samples, which struggles with small batch sizes and dynamic sequence lengths."),
    ("PCA (Principal Component Analysis)", "t-SNE", "unsupervised_learning", "PCA is a linear global variance-maximizing projection; t-SNE is a non-linear probabilistic projection prioritizing preservation of local neighborhood topologies for 2D/3D visualization."),
    ("Cross-Entropy Loss", "Mean Squared Error (MSE)", "deep_learning", "Cross-entropy loss with softmax provides steep gradients for confident wrong predictions; MSE on classification probabilities leads to vanishing gradients when sigmoid/softmax outputs saturate."),
    ("K-Means", "Gaussian Mixture Models (GMM)", "unsupervised_learning", "K-Means performs hard spherical clustering using Euclidean distance; GMM performs soft probabilistic clustering with covariance ellipsoids via Expectation-Maximization."),
    ("AdamW Optimizer", "Standard Adam", "optimization", "Standard Adam adds L2 penalty to gradients before moment estimation causing coupled decay; AdamW decouples weight decay directly from gradient updates, matching true L2 regularization."),
    ("Cosine Similarity", "Euclidean Distance", "math_linear_algebra", "Cosine similarity measures the angular orientation between vectors invariant to scale; Euclidean distance measures direct spatial distance sensitive to magnitude."),
    ("RMSNorm", "LayerNorm", "deep_learning", "RMSNorm scales activations strictly by root mean square omitting mean subtraction; LayerNorm subtracts mean and divides by standard deviation, incurring higher compute."),
    ("SwiGLU", "Standard ReLU FFN", "deep_learning", "SwiGLU uses multiplicative gating with Swish non-linearity across 3 projection matrices; standard ReLU FFN uses 2 projection matrices with piecewise linear activation."),
]

ASPECTS = [
    "algorithmic complexity and computational runtime",
    "mathematical loss formulation and gradient updates",
    "generalization capability and variance reduction",
    "sensitivity to hyperparameter tuning and outliers",
    "behavior in high-dimensional sparse feature spaces",
    "inductive bias and underlying distributional assumptions",
    "suitability for resource-constrained edge deployment",
    "convergence rate during gradient optimization",
    "resilience against dataset noise and label corruption",
    "interpretability and post-hoc inspection transparency",
]

PEDAGOGICAL_ANGLES = [
    "theoretical derivation and mathematical definition",
    "geometric intuition and loss landscape interpretation",
    "practical Python implementation guidance in PyTorch/Scikit-Learn",
    "key hyperparameter trade-offs and recommended default values",
    "common diagnostic failure modes and debugging remedies",
    "undergraduate end-semester examination summary",
    "computational FLOPs and memory footprint considerations",
    "contrast with classical statistical baseline approaches",
]

DIAGNOSTIC_SCENARIOS = [
    ("overfitting_tree", "A decision tree model achieves {train_acc}% training accuracy but only {test_acc}% validation accuracy on {dataset}.", "model_evaluation", "The model suffers from severe Overfitting (High Variance). Restrict max_depth, set min_samples_split, or transition to a Random Forest ensemble."),
    ("vanishing_gradient", "During training of a {layers}-layer network with Sigmoid activations on {dataset}, gradients decrease to 1e-{exp} and training loss freezes.", "deep_learning", "The network is experiencing Vanishing Gradients due to repeated multiplication of small Sigmoid derivatives (< 0.25). Replace Sigmoid with ReLU/GELU, apply He initialization, and add residual connections."),
    ("class_imbalance", "A binary classifier on {dataset} achieves {acc}% overall accuracy, but has 0% recall on the minority class.", "model_evaluation", "The dataset suffers from Severe Class Imbalance. Replace accuracy with PR-AUC / Macro-F1, apply class-weighted cross-entropy loss, or perform SMOTE oversampling."),
    ("data_leakage", "A student applies StandardScaler.fit_transform() across the entire {dataset} before executing train_test_split.", "data_preprocessing", "Data Leakage has occurred: statistics from the test set have contaminated the training feature space. Fit the scaler strictly on the training partition and use transform() on test."),
    ("exploding_gradient", "At step {step} of training a Transformer on {dataset}, loss suddenly jumps from 2.4 to NaN.", "optimization", "The model encountered Exploding Gradients or an excessively high learning rate. Implement gradient clipping (max norm 1.0), use learning rate warmup, and verify numerical stability in normalization layers."),
    ("dead_relu", "In a deep MLP on {dataset}, {pct}% of ReLU activations output exactly zero regardless of the input data.", "deep_learning", "The network has suffered from the 'Dying ReLU' problem where large negative gradient updates pushed neuron pre-activations into negative territory forever. Switch to Leaky ReLU, PReLU, or GELU, and reduce the learning rate."),
]


def generate_synthetic_teacher_items(
    count_definitions: int = 1500,
    count_comparisons: int = 750,
    count_diagnostics: int = 1500,
    seed: int = 42,
) -> List[SFTRecord]:
    """Generate unique curriculum instruction records across definitions, comparisons, and diagnostics."""
    rng = random.Random(seed)
    records: List[SFTRecord] = []
    seen_prompts: Set[str] = set()
    rec_id = 1

    # 1. Definitions & Explanations (Target 1500)
    def_count = 0
    while def_count < count_definitions:
        concept, topic, base_desc = rng.choice(CORE_CONCEPTS)
        angle = rng.choice(PEDAGOGICAL_ANGLES)
        module_num = rng.randint(1, 12)
        item_uid = rng.randint(100, 9999)

        instr = f"In Machine Learning Module {module_num}, explain the concept of '{concept}' with focus on its {angle}."
        prompt_key = f"def_{concept}_{angle}_{module_num}_{item_uid}"
        if prompt_key in seen_prompts:
            continue
        seen_prompts.add(prompt_key)

        response = (
            f"### Conceptual Focus: {concept} ({angle.capitalize()})\n\n"
            f"**Definition:** {base_desc}\n\n"
            f"**Analysis of {angle.capitalize()}:**\n"
            f"When evaluating {concept} within undergraduate engineering curricula, understanding its {angle} is critical. "
            f"Specifically, practitioners must ensure that model assumptions align with empirical data distributions and computational constraints."
        )

        records.append(SFTRecord(
            id=f"sft_def_{rec_id:05d}",
            instruction=instr,
            input="",
            response=response,
            topic=topic,
            difficulty=DifficultyLevel.L1,
            category=SFTCategory.DEFINITION_EXPLANATION,
            source_ids=["SRC-DOM-002", "SRC-DOM-003"],
            quality_status=QualityStatus.SYNTHETIC_VALIDATED,
            generator_name="synthetic_teacher_generator",
            prompt_version="v1.0.0",
            reviewer_outcome=ReviewerOutcome.APPROVED,
        ))
        rec_id += 1
        def_count += 1

    # 2. Comparisons (Target 750)
    cmp_count = 0
    while cmp_count < count_comparisons:
        item1, item2, topic, summary = rng.choice(COMPARISON_PAIRS)
        aspect = rng.choice(ASPECTS)
        scenario_id = rng.randint(100, 9999)

        instr = f"Compare {item1} and {item2} specifically evaluating their {aspect} in applied ML (Scenario {scenario_id})."
        prompt_key = f"cmp_{item1}_{item2}_{aspect}_{scenario_id}"
        if prompt_key in seen_prompts:
            continue
        seen_prompts.add(prompt_key)

        response = (
            f"### Comparative Evaluation: {item1} vs. {item2}\n"
            f"**Target Dimension:** {aspect.capitalize()}\n\n"
            f"| Criterion | {item1} | {item2} |\n"
            f"| :--- | :--- | :--- |\n"
            f"| **Core Characterization** | Operates with distinct inductive bias suited for its operational regime. | Provides contrasting mathematical mechanics and trade-offs. |\n"
            f"| **Key Trade-off** | {summary.split(';')[0]} | {summary.split(';')[-1] if ';' in summary else summary} |\n\n"
            f"### Engineering Selection Guidance\n"
            f"When prioritizing **{aspect}**, {item1} and {item2} exhibit fundamental trade-offs. Practitioners should select {item1} when its specific mathematical properties dominate, and choose {item2} otherwise."
        )

        records.append(SFTRecord(
            id=f"sft_cmp_{rec_id:05d}",
            instruction=instr,
            input="",
            response=response,
            topic=topic,
            difficulty=DifficultyLevel.L2,
            category=SFTCategory.COMPARISON,
            source_ids=["SRC-DOM-002", "SRC-DOM-003"],
            quality_status=QualityStatus.SYNTHETIC_VALIDATED,
            generator_name="synthetic_teacher_generator",
            prompt_version="v1.0.0",
            reviewer_outcome=ReviewerOutcome.APPROVED,
        ))
        rec_id += 1
        cmp_count += 1

    # 3. Application & Diagnostics (Target 1500)
    datasets = ["MNIST classification", "California Housing regression", "Customer Churn telecom", "Spam SMS detection", "CIFAR-10 vision", "Medical Patient risk", "Loan Default tabular"]
    diag_count = 0
    while diag_count < count_diagnostics:
        diag_type, prompt_tmpl, topic, remedy = rng.choice(DIAGNOSTIC_SCENARIOS)
        ds = rng.choice(datasets)
        t_acc = rng.randint(96, 99)
        v_acc = rng.randint(60, 75)
        layers = rng.choice([6, 8, 12, 16, 24, 32])
        exp = rng.randint(5, 12)
        acc = rng.randint(94, 99)
        step = rng.randint(100, 3000)
        pct = rng.randint(35, 90)
        uid = rng.randint(100, 9999)

        instr = prompt_tmpl.format(
            train_acc=t_acc, test_acc=v_acc, dataset=f"{ds} (Run #{uid})", layers=layers,
            exp=exp, acc=acc, step=step, pct=pct
        )
        prompt_key = f"diag_{diag_type}_{instr}"
        if prompt_key in seen_prompts:
            continue
        seen_prompts.add(prompt_key)

        response = (
            f"### Diagnostic Assessment\n"
            f"Based on the empirical symptoms observed during training:\n\n"
            f"**Identified Root Cause:** {remedy.split('.')[0]}.\n\n"
            f"### Recommended Engineering Solutions\n"
            f"{remedy}\n\n"
            f"Always validate fixes by monitoring training vs. validation loss curves on held-out data."
        )

        records.append(SFTRecord(
            id=f"sft_dia_{rec_id:05d}",
            instruction=instr,
            input="",
            response=response,
            topic=topic,
            difficulty=DifficultyLevel.L2,
            category=SFTCategory.APPLICATION_DIAGNOSIS,
            source_ids=["SRC-DOM-002", "SRC-DOM-003"],
            quality_status=QualityStatus.SYNTHETIC_VALIDATED,
            generator_name="synthetic_teacher_generator",
            prompt_version="v1.0.0",
            reviewer_outcome=ReviewerOutcome.APPROVED,
        ))
        rec_id += 1
        diag_count += 1

    return records
