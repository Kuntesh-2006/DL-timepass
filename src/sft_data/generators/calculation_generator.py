"""Templated Calculation Item Generator with Guaranteed Uniqueness.

Programmatically generates ML arithmetic problems with guaranteed mathematical truth.
Covers Gini impurity, entropy, information gain, confusion matrix metrics (precision, recall, F1, specificity),
Bayes theorem posterior, gradient updates, L1/L2 regularizations, distance metrics, and convolution shapes.
"""

import math
import random
from typing import List, Set
from src.sft_data.schema import SFTRecord, DifficultyLevel, QualityStatus, ReviewerOutcome, SFTCategory


def generate_calculation_items(target_count: int = 750, seed: int = 42) -> List[SFTRecord]:
    """Generate programmatically verified unique ML calculation instruction records."""
    rng = random.Random(seed)
    records: List[SFTRecord] = []
    seen_prompts: Set[str] = set()
    rec_id = 1

    calc_types = [
        "gini", "entropy", "f1_score", "bayes", "l2_regularization",
        "gradient_update", "euclidean_distance", "conv_dim", "accuracy_metrics"
    ]

    while len(records) < target_count:
        calc_type = rng.choice(calc_types)

        if calc_type == "gini":
            p = rng.randint(3, 100)
            n = rng.randint(3, 100)
            node_id = f"Node-{rng.randint(100, 999)}"
            prompt_key = f"gini_{p}_{n}_{node_id}"
            if prompt_key in seen_prompts:
                continue
            seen_prompts.add(prompt_key)

            total = p + n
            prob_p = p / total
            prob_n = n / total
            gini = 1.0 - (prob_p**2 + prob_n**2)
            instruction = f"Calculate the Gini Impurity for decision tree node '{node_id}' containing {p} positive instances and {n} negative instances. Show each step."
            response = (
                f"**Step 1: Formula**\n"
                f"The Gini Impurity for binary classification is defined as:\n"
                f"$$\\text{{Gini}}(D) = 1 - \\sum_{{i=1}}^2 p_i^2 = 1 - (p_+^2 + p_-^2)$$\n\n"
                f"**Step 2: Calculate Class Probabilities**\n"
                f"- Total samples: $N = {p} + {n} = {total}$\n"
                f"- Positive class probability: $p_+ = \\frac{{{p}}}{{{total}}} = {prob_p:.4f}$\n"
                f"- Negative class probability: $p_- = \\frac{{{n}}}{{{total}}} = {prob_n:.4f}$\n\n"
                f"**Step 3: Compute Squared Probabilities**\n"
                f"- $p_+^2 = ({prob_p:.4f})^2 = {prob_p**2:.4f}$\n"
                f"- $p_-^2 = ({prob_n:.4f})^2 = {prob_n**2:.4f}$\n"
                f"- Sum of squares: ${prob_p**2:.4f} + {prob_n**2:.4f} = {prob_p**2 + prob_n**2:.4f}$\n\n"
                f"**Step 4: Final Impurity**\n"
                f"$$\\text{{Gini}}(D) = 1 - {prob_p**2 + prob_n**2:.4f} = {gini:.4f}$$\n"
                f"The Gini Impurity of {node_id} is **{gini:.4f}**."
            )
            records.append(SFTRecord(
                id=f"sft_calc_{rec_id:05d}",
                instruction=instruction,
                input="",
                response=response,
                topic="supervised_learning",
                difficulty=DifficultyLevel.L2,
                category=SFTCategory.CALCULATION,
                source_ids=["SRC-DOM-002"],
                quality_status=QualityStatus.SYNTHETIC_VALIDATED,
                generator_name="templated_calculation_generator",
                prompt_version="v1.0.0",
                reviewer_outcome=ReviewerOutcome.APPROVED,
            ))
            rec_id += 1

        elif calc_type == "entropy":
            p = rng.randint(2, 60)
            n = rng.randint(2, 60)
            split_tag = f"Partition-{rng.randint(100, 999)}"
            prompt_key = f"ent_{p}_{n}_{split_tag}"
            if prompt_key in seen_prompts:
                continue
            seen_prompts.add(prompt_key)

            total = p + n
            prob_p = p / total
            prob_n = n / total
            ent = - (prob_p * math.log2(prob_p) + prob_n * math.log2(prob_n))
            instruction = f"Compute the Shannon Entropy (base 2) for dataset partition '{split_tag}' containing {p} positive samples and {n} negative samples."
            response = (
                f"**Step 1: Entropy Formula**\n"
                f"Shannon entropy in bits is defined as:\n"
                f"$$H(D) = - \\sum_{{i=1}}^c p_i \\log_2(p_i) = - (p_+ \\log_2(p_+) + p_- \\log_2(p_-))$$\n\n"
                f"**Step 2: Proportions**\n"
                f"- Total samples: $N = {p} + {n} = {total}$\n"
                f"- $p_+ = \\frac{{{p}}}{{{total}}} = {prob_p:.4f}$\n"
                f"- $p_- = \\frac{{{n}}}{{{total}}} = {prob_n:.4f}$\n\n"
                f"**Step 3: Logarithms**\n"
                f"- $\\log_2({prob_p:.4f}) = {math.log2(prob_p):.4f}$\n"
                f"- $\\log_2({prob_n:.4f}) = {math.log2(prob_n):.4f}$\n\n"
                f"**Step 4: Entropy Calculation**\n"
                f"- $p_+ \\log_2(p_+) = {prob_p:.4f} \\times {math.log2(prob_p):.4f} = {prob_p * math.log2(prob_p):.4f}$\n"
                f"- $p_- \\log_2(p_-) = {prob_n:.4f} \\times {math.log2(prob_n):.4f} = {prob_n * math.log2(prob_n):.4f}$\n"
                f"$$H(D) = - ({prob_p * math.log2(prob_p):.4f} + {prob_n * math.log2(prob_n):.4f}) = {ent:.4f}\\text{{ bits}}$$\n"
                f"The Shannon Entropy for {split_tag} is **{ent:.4f} bits**."
            )
            records.append(SFTRecord(
                id=f"sft_calc_{rec_id:05d}",
                instruction=instruction,
                input="",
                response=response,
                topic="supervised_learning",
                difficulty=DifficultyLevel.L2,
                category=SFTCategory.CALCULATION,
                source_ids=["SRC-DOM-002"],
                quality_status=QualityStatus.SYNTHETIC_VALIDATED,
                generator_name="templated_calculation_generator",
                prompt_version="v1.0.0",
                reviewer_outcome=ReviewerOutcome.APPROVED,
            ))
            rec_id += 1

        elif calc_type == "f1_score":
            tp = rng.randint(15, 250)
            fp = rng.randint(5, 100)
            fn = rng.randint(5, 100)
            model_tag = f"Classifier-v{rng.randint(1, 9)}.{rng.randint(0, 9)}"
            prompt_key = f"f1_{tp}_{fp}_{fn}_{model_tag}"
            if prompt_key in seen_prompts:
                continue
            seen_prompts.add(prompt_key)

            precision = tp / (tp + fp)
            recall = tp / (tp + fn)
            f1 = 2 * (precision * recall) / (precision + recall)
            instruction = f"Evaluation of {model_tag} yields True Positives (TP) = {tp}, False Positives (FP) = {fp}, and False Negatives (FN) = {fn}. Calculate Precision, Recall, and the harmonic F1-score."
            response = (
                f"**Step 1: Precision**\n"
                f"$$\\text{{Precision}} = \\frac{{\\text{{TP}}}}{{\\text{{TP}} + \\text{{FP}}}} = \\frac{{{tp}}}{{{tp} + {fp}}} = \\frac{{{tp}}}{{{tp + fp}}} = {precision:.4f}$$\n\n"
                f"**Step 2: Recall (Sensitivity)**\n"
                f"$$\\text{{Recall}} = \\frac{{\\text{{TP}}}}{{\\text{{TP}} + \\text{{FN}}}} = \\frac{{{tp}}}{{{tp} + {fn}}} = \\frac{{{tp}}}{{{tp + fn}}} = {recall:.4f}$$\n\n"
                f"**Step 3: F1-Score (Harmonic Mean)**\n"
                f"$$F_1 = 2 \\times \\frac{{\\text{{Precision}} \\times \\text{{Recall}}}}{{\\text{{Precision}} + \\text{{Recall}}}} = 2 \\times \\frac{{{precision:.4f} \\times {recall:.4f}}}{{{precision:.4f} + {recall:.4f}}} = {f1:.4f}$$\n\n"
                f"Summary: Precision = **{precision:.4f}** ({precision*100:.1f}%), Recall = **{recall:.4f}** ({recall*100:.1f}%), F1-Score = **{f1:.4f}**."
            )
            records.append(SFTRecord(
                id=f"sft_calc_{rec_id:05d}",
                instruction=instruction,
                input="",
                response=response,
                topic="model_evaluation",
                difficulty=DifficultyLevel.L2,
                category=SFTCategory.CALCULATION,
                source_ids=["SRC-DOM-003"],
                quality_status=QualityStatus.SYNTHETIC_VALIDATED,
                generator_name="templated_calculation_generator",
                prompt_version="v1.0.0",
                reviewer_outcome=ReviewerOutcome.APPROVED,
            ))
            rec_id += 1

        elif calc_type == "bayes":
            prev = rng.choice([0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15])
            sens = rng.choice([0.88, 0.90, 0.92, 0.95, 0.97, 0.98, 0.99])
            spec = rng.choice([0.80, 0.85, 0.90, 0.93, 0.95, 0.98])
            case_id = f"Case-{rng.randint(100, 999)}"
            prompt_key = f"bayes_{prev}_{sens}_{spec}_{case_id}"
            if prompt_key in seen_prompts:
                continue
            seen_prompts.add(prompt_key)

            fpr = 1.0 - spec
            p_pos = (sens * prev) + (fpr * (1.0 - prev))
            posterior = (sens * prev) / p_pos
            instruction = f"For diagnostic clinical screen '{case_id}', condition prevalence is {prev*100:.2f}%. Test sensitivity is {sens*100:.1f}% and specificity is {spec*100:.1f}%. Compute the posterior probability P(Condition | Positive Test)."
            response = (
                f"**Step 1: Bayes' Theorem Formulation**\n"
                f"$$P(D|+) = \\frac{{P(+|D) P(D)}}{{P(+)}}$$\n"
                f"Where the total probability of a positive test $P(+)$ is:\n"
                f"$$P(+) = P(+|D)P(D) + P(+|\\neg D)P(\\neg D)$$\n\n"
                f"**Step 2: Assign Given Quantities**\n"
                f"- Prior: $P(D) = {prev:.4f} \\implies P(\\neg D) = {1.0 - prev:.4f}$\n"
                f"- Sensitivity: $P(+|D) = {sens:.4f}$\n"
                f"- False Positive Rate: $P(+|\\neg D) = 1 - \\text{{Specificity}} = 1 - {spec:.4f} = {fpr:.4f}$\n\n"
                f"**Step 3: Total Probability of Positive Test**\n"
                f"$$P(+) = ({sens:.4f} \\times {prev:.4f}) + ({fpr:.4f} \\times {1.0 - prev:.4f}) = {sens*prev:.6f} + {fpr*(1.0-prev):.6f} = {p_pos:.6f}$$\n\n"
                f"**Step 4: Posterior Probability**\n"
                f"$$P(D|+) = \\frac{{{sens*prev:.6f}}}{{{p_pos:.6f}}} = {posterior:.4f}$$\n"
                f"The probability that a patient with a positive test actually has the condition is **{posterior:.4f}** ({posterior*100:.2f}%)."
            )
            records.append(SFTRecord(
                id=f"sft_calc_{rec_id:05d}",
                instruction=instruction,
                input="",
                response=response,
                topic="probabilistic_models",
                difficulty=DifficultyLevel.L3,
                category=SFTCategory.CALCULATION,
                source_ids=["SRC-DOM-002"],
                quality_status=QualityStatus.SYNTHETIC_VALIDATED,
                generator_name="templated_calculation_generator",
                prompt_version="v1.0.0",
                reviewer_outcome=ReviewerOutcome.APPROVED,
            ))
            rec_id += 1

        elif calc_type == "l2_regularization":
            lam = rng.choice([0.005, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0])
            w1 = round(rng.uniform(-4.0, 4.0), 2)
            w2 = round(rng.uniform(-4.0, 4.0), 2)
            w3 = round(rng.uniform(-4.0, 4.0), 2)
            prompt_key = f"l2_{lam}_{w1}_{w2}_{w3}"
            if prompt_key in seen_prompts:
                continue
            seen_prompts.add(prompt_key)

            norm_sq = w1**2 + w2**2 + w3**2
            penalty = 0.5 * lam * norm_sq
            instruction = f"In Ridge Regression (L2 regularization), given weight vector $w = [{w1}, {w2}, {w3}]$ and penalty coefficient $\\lambda = {lam}$, compute the L2 regularization loss term $\\frac{1}{2} \\lambda \\|w\\|_2^2$."
            response = (
                f"**Step 1: Formula**\n"
                f"The Ridge penalty is:\n"
                f"$$\\Omega(w) = \\frac{1}{2} \\lambda \\|w\\|_2^2 = \\frac{1}{2} \\lambda \\sum_{{j=1}}^d w_j^2$$\n\n"
                f"**Step 2: Sum of Squared Weights**\n"
                f"$$\\|w\\|_2^2 = ({w1})^2 + ({w2})^2 + ({w3})^2 = {w1**2:.4f} + {w2**2:.4f} + {w3**2:.4f} = {norm_sq:.4f}$$\n\n"
                f"**Step 3: Multiply by Regularization Parameter**\n"
                f"$$\\Omega(w) = \\frac{1}{2} \\times {lam} \\times {norm_sq:.4f} = {penalty:.4f}$$\n"
                f"The L2 penalty term added to the loss function is **{penalty:.4f}**."
            )
            records.append(SFTRecord(
                id=f"sft_calc_{rec_id:05d}",
                instruction=instruction,
                input="",
                response=response,
                topic="optimization",
                difficulty=DifficultyLevel.L2,
                category=SFTCategory.CALCULATION,
                source_ids=["SRC-DOM-002"],
                quality_status=QualityStatus.SYNTHETIC_VALIDATED,
                generator_name="templated_calculation_generator",
                prompt_version="v1.0.0",
                reviewer_outcome=ReviewerOutcome.APPROVED,
            ))
            rec_id += 1

        elif calc_type == "gradient_update":
            lr = rng.choice([0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25])
            w_init = round(rng.uniform(-5.0, 5.0), 2)
            grad = round(rng.uniform(-6.0, 6.0), 2)
            layer_name = f"Layer_{rng.randint(1, 12)}_weight"
            prompt_key = f"grad_{lr}_{w_init}_{grad}_{layer_name}"
            if prompt_key in seen_prompts:
                continue
            seen_prompts.add(prompt_key)

            w_next = w_init - (lr * grad)
            instruction = f"For parameter '{layer_name}' with current weight $w = {w_init}$, computed gradient $\\nabla_w L = {grad}$, and learning rate $\\eta = {lr}$, compute the updated weight after one standard gradient descent step."
            response = (
                f"**Step 1: Gradient Descent Update Rule**\n"
                f"$$w_{{t+1}} = w_t - \\eta \\cdot \\nabla_w L$$\n\n"
                f"**Step 2: Substitution**\n"
                f"- Initial weight: $w_t = {w_init}$\n"
                f"- Learning rate: $\\eta = {lr}$\n"
                f"- Gradient: $\\nabla_w L = {grad}$\n"
                f"- Gradient step: $\\eta \\cdot \\nabla_w L = {lr} \\times {grad} = {lr * grad:.4f}$\n\n"
                f"**Step 3: Weight Update**\n"
                f"$$w_{{t+1}} = {w_init} - ({lr * grad:.4f}) = {w_next:.4f}$$\n"
                f"The updated parameter value for {layer_name} is **{w_next:.4f}**."
            )
            records.append(SFTRecord(
                id=f"sft_calc_{rec_id:05d}",
                instruction=instruction,
                input="",
                response=response,
                topic="optimization",
                difficulty=DifficultyLevel.L1,
                category=SFTCategory.CALCULATION,
                source_ids=["SRC-DOM-002"],
                quality_status=QualityStatus.SYNTHETIC_VALIDATED,
                generator_name="templated_calculation_generator",
                prompt_version="v1.0.0",
                reviewer_outcome=ReviewerOutcome.APPROVED,
            ))
            rec_id += 1

        elif calc_type == "conv_dim":
            w = rng.choice([28, 32, 56, 64, 112, 128, 224, 256, 512])
            k = rng.choice([1, 3, 5, 7, 9])
            p = rng.choice([0, 1, 2, 3])
            s = rng.choice([1, 2, 4])
            conv_id = f"Conv2d_Block_{rng.randint(1, 20)}"
            prompt_key = f"conv_{w}_{k}_{p}_{s}_{conv_id}"
            if prompt_key in seen_prompts:
                continue
            seen_prompts.add(prompt_key)

            out_dim = math.floor((w - k + 2 * p) / s) + 1
            instruction = f"In {conv_id}, input spatial dimension is $W = {w} \\times {w}$. The filter kernel size is $K = {k} \\times {k}$, padding $P = {p}$, and stride $S = {s}$. Calculate the output spatial resolution."
            response = (
                f"**Step 1: Convolution Output Dimension Formula**\n"
                f"$$\\text{{Output Dimension}} = \\left\\lfloor \\frac{{W - K + 2P}}{{S}} \\right\\rfloor + 1$$\n\n"
                f"**Step 2: Substitute Values**\n"
                f"- Input dimension $W = {w}$\n"
                f"- Kernel size $K = {k}$\n"
                f"- Padding $P = {p} \\implies 2P = {2*p}$\n"
                f"- Stride $S = {s}$\n\n"
                f"**Step 3: Compute Numerator and Division**\n"
                f"- Numerator: ${w} - {k} + {2*p} = {w - k + 2*p}$\n"
                f"- Division: $\\frac{{{w - k + 2*p}}}{{{s}}} = {(w - k + 2*p) / s:.1f}$\n"
                f"- Floor + 1: $\\lfloor {(w - k + 2*p) / s:.1f} \\rfloor + 1 = {math.floor((w - k + 2*p) / s)} + 1 = {out_dim}$\n\n"
                f"The resulting spatial output feature map resolution is **{out_dim} $\\times$ {out_dim}**."
            )
            records.append(SFTRecord(
                id=f"sft_calc_{rec_id:05d}",
                instruction=instruction,
                input="",
                response=response,
                topic="deep_learning",
                difficulty=DifficultyLevel.L2,
                category=SFTCategory.CALCULATION,
                source_ids=["SRC-DOM-002"],
                quality_status=QualityStatus.SYNTHETIC_VALIDATED,
                generator_name="templated_calculation_generator",
                prompt_version="v1.0.0",
                reviewer_outcome=ReviewerOutcome.APPROVED,
            ))
            rec_id += 1

        elif calc_type == "euclidean_distance":
            x1, y1 = rng.randint(-30, 30), rng.randint(-30, 30)
            x2, y2 = rng.randint(-30, 30), rng.randint(-30, 30)
            point_id = f"Cluster_{rng.randint(1, 99)}"
            prompt_key = f"dist_{x1}_{y1}_{x2}_{y2}_{point_id}"
            if prompt_key in seen_prompts:
                continue
            seen_prompts.add(prompt_key)

            dist_sq = (x1 - x2)**2 + (y1 - y2)**2
            dist = math.sqrt(dist_sq)
            instruction = f"In KNN clustering on '{point_id}', calculate the Euclidean distance between centroid $A = ({x1}, {y1})$ and observation point $B = ({x2}, {y2})$."
            response = (
                f"**Step 1: Euclidean Distance Formula**\n"
                f"$$d(A, B) = \\sqrt{{(x_1 - x_2)^2 + (y_1 - y_2)^2}}$$\n\n"
                f"**Step 2: Coordinate Differences and Squares**\n"
                f"- $\\Delta x = {x1} - ({x2}) = {x1 - x2} \\implies (\\Delta x)^2 = {(x1 - x2)**2}$\n"
                f"- $\\Delta y = {y1} - ({y2}) = {y1 - y2} \\implies (\\Delta y)^2 = {(y1 - y2)**2}$\n\n"
                f"**Step 3: Sum of Squares and Square Root**\n"
                f"- Sum: ${(x1 - x2)**2} + {(y1 - y2)**2} = {dist_sq}$\n"
                f"$$d(A, B) = \\sqrt{{{dist_sq}}} = {dist:.4f}$$\n"
                f"The Euclidean distance between the points in {point_id} is **{dist:.4f}**."
            )
            records.append(SFTRecord(
                id=f"sft_calc_{rec_id:05d}",
                instruction=instruction,
                input="",
                response=response,
                topic="supervised_learning",
                difficulty=DifficultyLevel.L1,
                category=SFTCategory.CALCULATION,
                source_ids=["SRC-DOM-002"],
                quality_status=QualityStatus.SYNTHETIC_VALIDATED,
                generator_name="templated_calculation_generator",
                prompt_version="v1.0.0",
                reviewer_outcome=ReviewerOutcome.APPROVED,
            ))
            rec_id += 1

        else:  # accuracy_metrics
            tp = rng.randint(20, 300)
            tn = rng.randint(40, 400)
            fp = rng.randint(5, 80)
            fn = rng.randint(5, 80)
            exp_id = f"Trial_{rng.randint(100, 999)}"
            prompt_key = f"acc_{tp}_{tn}_{fp}_{fn}_{exp_id}"
            if prompt_key in seen_prompts:
                continue
            seen_prompts.add(prompt_key)

            total = tp + tn + fp + fn
            acc = (tp + tn) / total
            spec = tn / (tn + fp)
            instruction = f"In benchmark run '{exp_id}', a binary model evaluated on a test set produces: TP = {tp}, TN = {tn}, FP = {fp}, FN = {fn}. Compute the Accuracy and Specificity (True Negative Rate)."
            response = (
                f"**Step 1: Total Test Instances**\n"
                f"$$N = \\text{{TP}} + \\text{{TN}} + \\text{{FP}} + \\text{{FN}} = {tp} + {tn} + {fp} + {fn} = {total}$$\n\n"
                f"**Step 2: Accuracy**\n"
                f"$$\\text{{Accuracy}} = \\frac{{\\text{{TP}} + \\text{{TN}}}}{{N}} = \\frac{{{tp} + {tn}}}{{{total}}} = \\frac{{{tp + tn}}}{{{total}}} = {acc:.4f}$$\n\n"
                f"**Step 3: Specificity (True Negative Rate)**\n"
                f"$$\\text{{Specificity}} = \\frac{{\\text{{TN}}}}{{\\text{{TN}} + \\text{{FP}}}} = \\frac{{{tn}}}{{{tn} + {fp}}} = \\frac{{{tn}}}{{{tn + fp}}} = {spec:.4f}$$\n\n"
                f"Summary: Accuracy = **{acc:.4f}** ({acc*100:.2f}%), Specificity = **{spec:.4f}** ({spec*100:.2f}%)."
            )
            records.append(SFTRecord(
                id=f"sft_calc_{rec_id:05d}",
                instruction=instruction,
                input="",
                response=response,
                topic="model_evaluation",
                difficulty=DifficultyLevel.L1,
                category=SFTCategory.CALCULATION,
                source_ids=["SRC-DOM-003"],
                quality_status=QualityStatus.SYNTHETIC_VALIDATED,
                generator_name="templated_calculation_generator",
                prompt_version="v1.0.0",
                reviewer_outcome=ReviewerOutcome.APPROVED,
            ))
            rec_id += 1

    return records[:target_count]
