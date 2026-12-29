"""Evaluation metrics (accuracy, macro F1, confusion matrix, confidence intervals)."""

from __future__ import annotations

import collections
import math
import random
from collections.abc import Sequence


def compute_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
) -> dict:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    n = len(y_true)
    if n == 0:
        raise ValueError("Cannot compute metrics on empty inputs.")

    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / n

    # Confusion matrix: true -> pred -> count
    cm: dict[str, dict[str, int]] = {t: {p: 0 for p in labels} for t in labels}
    invalid_preds = 0
    for t, p in zip(y_true, y_pred):
        if p in cm[t]:
            cm[t][p] += 1
        else:
            invalid_preds += 1

    per_class: dict[str, dict[str, float | int]] = {}
    f1s: list[float] = []
    for label in labels:
        tp = cm[label][label]
        fp = sum(cm[other][label] for other in labels if other != label)
        fn = sum(cm[label][other] for other in labels if other != label)
        support = sum(cm[label].values())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        f1s.append(f1)
        per_class[label] = {
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

    macro_f1 = sum(f1s) / len(f1s)
    ci_low, ci_high = wilson_ci_95(correct, n)

    confusions = collections.Counter()
    for t, p in zip(y_true, y_pred):
        if t != p:
            confusions[(t, p)] += 1
    top_confusions = [
        {"true": t, "pred": p, "count": c}
        for (t, p), c in confusions.most_common(10)
    ]

    return {
        "n": n,
        "correct": correct,
        "invalid_predictions": invalid_preds,
        "accuracy": round(accuracy, 4),
        "accuracy_ci95": [round(ci_low, 4), round(ci_high, 4)],
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "top_confusions": top_confusions,
        "confusion_matrix": cm,
    }


def wilson_ci_95(correct: int, n: int) -> tuple[float, float]:
    """95% Wilson score confidence interval for a binomial proportion."""
    z = 1.959963984540054
    p = correct / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def paired_comparison(
    preds_a: Sequence[dict],
    preds_b: Sequence[dict],
    *,
    n_bootstrap: int = 5000,
    seed: int = 42,
) -> dict:
    """Example-by-example comparison (exact two-sided McNemar + paired bootstrap CI).

    Expects prediction lists with keys 'source_row' and 'correct'.
    """
    map_a = {r["source_row"]: bool(r["correct"]) for r in preds_a}
    map_b = {r["source_row"]: bool(r["correct"]) for r in preds_b}
    common = sorted(set(map_a) & set(map_b))
    if not common:
        raise ValueError("No overlapping source_row examples between predictions.")

    both_right = 0
    both_wrong = 0
    a_only = 0
    b_only = 0
    diffs: list[int] = []
    for row in common:
        ca, cb = map_a[row], map_b[row]
        diffs.append(int(cb) - int(ca))
        if ca and cb:
            both_right += 1
        elif not ca and not cb:
            both_wrong += 1
        elif ca and not cb:
            a_only += 1
        else:
            b_only += 1

    n = len(common)
    acc_a = (both_right + a_only) / n
    acc_b = (both_right + b_only) / n
    delta = acc_b - acc_a

    # Exact two-sided binomial test on discordant pairs (McNemar exact)
    discordant = a_only + b_only
    if discordant == 0:
        p_value = 1.0
    else:
        k = min(a_only, b_only)
        tail = sum(math.comb(discordant, i) for i in range(k + 1)) / (2 ** discordant)
        p_value = min(1.0, 2.0 * tail)

    # Paired bootstrap 95% CI on (acc_b - acc_a)
    rng = random.Random(seed)
    boot_deltas = sorted(
        sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_bootstrap)
    )
    ci_low = boot_deltas[int(0.025 * n_bootstrap)]
    ci_high = boot_deltas[int(0.975 * n_bootstrap)]

    return {
        "n": n,
        "acc_a": round(acc_a, 4),
        "acc_b": round(acc_b, 4),
        "delta_b_minus_a": round(delta, 4),
        "bootstrap_ci95": [round(ci_low, 4), round(ci_high, 4)],
        "discordant_a_only": a_only,
        "discordant_b_only": b_only,
        "both_correct": both_right,
        "both_wrong": both_wrong,
        "mcnemar_exact_p": round(p_value, 4),
    }
