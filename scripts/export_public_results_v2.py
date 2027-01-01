"""Export sanitized, git-trackable Phase 2 public result artifacts into results/.

Reads local runs/v2_state.json (and Phase 1 results/test_predictions.json for paired
comparisons against Baseline A and Clean Arm D) and writes:
  - results/summary_v2.json
  - results/test_predictions_v2.json

Never writes GCP project IDs, billing IDs, or local absolute paths.

Usage:
    .venv/bin/python scripts/export_public_results_v2.py
"""

from __future__ import annotations

import csv
import json
import random
import statistics
from collections import Counter

from prompt_evolution.config import CACHE_DIR, DATA_DIR, REPO_ROOT, RUNS_DIR
from prompt_evolution.data import load_split
from prompt_evolution.metrics import paired_comparison

RESULTS_DIR = REPO_ROOT / "results"


def mean_paired_bootstrap(
    preds_a: list[list[dict]],
    preds_b: list[list[dict]],
    *,
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> dict:
    rids = sorted({r["source_row"] for r in preds_a[0]})
    ma = [{r["source_row"]: int(bool(r["correct"])) for r in p} for p in preds_a]
    mb = [{r["source_row"]: int(bool(r["correct"])) for r in p} for p in preds_b]
    k = len(preds_a)
    n = len(rids)
    per_row = [sum(mb[s][i] - ma[s][i] for s in range(k)) / k for i in rids]
    rng = random.Random(seed)
    boots = sorted(
        sum(rng.choices(per_row, k=n)) / n for _ in range(n_bootstrap)
    )
    return {
        "mean_delta": round(sum(per_row) / n, 4),
        "bootstrap_ci95": [
            round(boots[int(0.025 * n_bootstrap)], 4),
            round(boots[int(0.975 * n_bootstrap)], 4),
        ],
    }


def compact_preds(preds: list[dict]) -> list[dict]:
    return [
        {
            "source_row": r["source_row"],
            "true": r["true"],
            "pred": r["pred"],
            "correct": bool(r["correct"]),
        }
        for r in preds
    ]


def compact_calibrated_preds(preds: list[dict]) -> list[dict]:
    return [
        {
            "source_row": r["source_row"],
            "true": r["true"],
            "pred": r["pred"],
            "runner_up": r.get("runner_up"),
            "confidence": r.get("confidence"),
            "should_escalate": bool(r.get("should_escalate")),
            "correct": bool(r["correct"]),
        }
        for r in preds
    ]


def swap_intent_counts() -> dict[str, int]:
    """Count swapped rows per intent from data/decisions.csv + data/draft/*.csv."""
    row_to_intent: dict[str, str] = {}
    for split in ("evolution.csv", "validation.csv"):
        p = DATA_DIR / "draft" / split
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                row_to_intent[str(row["source_row"])] = row["intent"]

    counts: Counter[str] = Counter()
    dec_path = DATA_DIR / "decisions.csv"
    if dec_path.exists():
        with dec_path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("decision") == "swap":
                    intent = row_to_intent.get(str(row["source_row"]), "unknown")
                    counts[intent] += 1
    return dict(counts.most_common())


def top_error_pairs(preds_list: list[list[dict]], top_k: int = 10) -> list[dict]:
    """Aggregate (true -> pred) error counts averaged across a list of prediction runs."""
    c: Counter[tuple[str, str]] = Counter()
    for preds in preds_list:
        for r in preds:
            if not r["correct"]:
                c[(r["true"], r["pred"])] += 1
    k = max(len(preds_list), 1)
    return [
        {
            "true": t,
            "pred": p,
            "total_errors": cnt,
            "mean_errors_per_seed": round(cnt / k, 2),
        }
        for (t, p), cnt in c.most_common(top_k)
    ]


def compute_val_winner_stability(e21: dict) -> tuple[dict, dict]:
    """Compute offline bootstrap stability of Best-of-K validation winners for Exp 2.1.

    Reads cached individual validation predictions from .cache/eval_cache.jsonl and returns:
      - stability summary dict (for results/summary_v2.json)
      - compact per-example validation predictions dict (for results/val_predictions_v2.json)
    """
    val_rows = load_split("validation")
    cache_path = CACHE_DIR / "eval_cache.jsonl"
    cache: dict[tuple[str, int], str] = {}
    if cache_path.exists():
        with cache_path.open(encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                parts = rec["cache_key"].split("|")
                if (
                    len(parts) == 6
                    and parts[0] == "gemini-3.8-flash"
                    and parts[1] == "t=0.0"
                    and parts[2] == "tl=LOW"
                    and parts[4] == "en"
                ):
                    cache[(parts[3], int(parts[5]))] = rec["intent"]

    def _build_pool(items: dict[str, dict], *, skip_tag: str | None = None):
        pool = []
        preds_out: dict[str, list[dict]] = {}
        for tag, rec in items.items():
            if tag == skip_tag:
                continue
            ph = rec["prompt_hash"]
            vec: list[int] = []
            compact: list[dict] = []
            for ex in val_rows:
                pred = cache.get((ph, ex.source_row))
                if pred is None:
                    raise KeyError(f"Missing cached EN validation pred for {tag} ({ph}) row {ex.source_row}")
                ok = pred == ex.label("en")
                vec.append(1 if ok else 0)
                compact.append(
                    {
                        "source_row": ex.source_row,
                        "true": ex.label("en"),
                        "pred": pred,
                        "correct": ok,
                    }
                )
            pool.append((tag, rec, vec))
            preds_out[tag] = compact
        return pool, preds_out

    fa_pool, fa_preds = _build_pool(e21["factor_a_by_tag"], skip_tag="fixed8_t0")
    fb_pool, fb_preds = _build_pool(e21["factor_b_by_tag"])

    n_val = len(val_rows)
    rng = random.Random(42)

    def _bootstrap_all10(pool) -> dict:
        wins: Counter[str] = Counter()
        for _ in range(2000):
            idxs = [rng.randrange(n_val) for _ in range(n_val)]
            winner = max((sum(v[i] for i in idxs), -r["prompt_chars"], t) for t, r, v in pool)[2]
            wins[winner] += 1
        top_tag, top_cnt = wins.most_common(1)[0]
        return {
            "n_resamples": 2000,
            "val_correct_range": [min(sum(v) for _, _, v in pool), max(sum(v) for _, _, v in pool)],
            "top_winner": top_tag,
            "top_winner_share": round(top_cnt / 2000, 4),
            "distinct_winners": len(wins),
            "winners_ge_5pct": sum(1 for c in wins.values() if c >= 100),
            "top_5_shares": {t: round(c / 2000, 4) for t, c in wins.most_common(5)},
        }

    def _bootstrap_fixed5(pool) -> dict:
        orig_rates: list[float] = []
        n_ge5: list[int] = []
        for _ in range(100):
            sub = rng.sample(pool, 5)
            orig_w = max(sub, key=lambda x: (sum(x[2]), -x[1]["prompt_chars"]))[0]
            wins: Counter[str] = Counter()
            for _ in range(500):
                idxs = [rng.randrange(n_val) for _ in range(n_val)]
                winner = max((sum(v[i] for i in idxs), -r["prompt_chars"], t) for t, r, v in sub)[2]
                wins[winner] += 1
            orig_rates.append(wins[orig_w] / 500)
            n_ge5.append(sum(1 for c in wins.values() if c >= 25))
        return {
            "n_fixed5_sets": 100,
            "n_resamples_per_set": 500,
            "mean_orig_winner_stay_rate": round(statistics.mean(orig_rates), 4),
            "mean_candidates_ge_5pct": round(statistics.mean(n_ge5), 2),
        }

    stability = {
        "n_val_examples": n_val,
        "factor_a_all10": _bootstrap_all10(fa_pool),
        "factor_b_all10": _bootstrap_all10(fb_pool),
        "factor_a_fixed5": _bootstrap_fixed5(fa_pool),
        "factor_b_fixed5": _bootstrap_fixed5(fb_pool),
    }
    val_preds = {"exp_2_1_variance": {"factor_a": fa_preds, "factor_b": fb_preds}}
    return stability, val_preds


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    state_path = RUNS_DIR / "v2_state.json"
    if not state_path.exists():
        raise FileNotFoundError(f"Missing {state_path}")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    p1_preds = json.loads((RESULTS_DIR / "test_predictions.json").read_text(encoding="utf-8"))
    p1_summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))

    phase1_usd = float(p1_summary.get("total_project_usd", 59.48))
    cumulative_usd = round(float(state["budget"]["cumulative_project_usd"]), 2)
    phase2_usd = round(cumulative_usd - phase1_usd, 2)

    test_preds_v2: dict = {
        "exp_2_1_variance": {"factor_a": {}, "factor_b": {}},
        "exp_2_2_self_reflect": {"en": {}, "pt": {}},
        "exp_2_3_model_swap": {"en": {}, "pt": {}},
        "exp_2_4_dirty_labels": {"en": {}, "pt": {}},
        "exp_2_5_abstention": {"en": {}, "pt": {}},
    }

    # --- Exp 2.1: Variance Decomposition & Best-of-K ---
    e21 = state["exp_2_1_variance"]
    fa_summary: dict[str, dict] = {}
    fa_stoch_accs: list[float] = []
    fa_stoch_chars: list[int] = []
    for tag, rec in e21["factor_a_by_tag"].items():
        test_preds_v2["exp_2_1_variance"]["factor_a"][tag] = compact_preds(rec["test_predictions"])
        fa_summary[tag] = {
            "prompt_chars": rec["prompt_chars"],
            "val_acc": rec["val_acc"],
            "val_f1": rec["val_f1"],
            "test_acc": rec["test_acc"],
            "test_f1": rec["test_f1"],
        }
        if tag != "fixed8_t0":
            fa_stoch_accs.append(rec["test_acc"])
            fa_stoch_chars.append(rec["prompt_chars"])

    fb_summary: dict[str, dict] = {}
    fb_accs: list[float] = []
    fb_chars: list[int] = []
    for tag, rec in e21["factor_b_by_tag"].items():
        test_preds_v2["exp_2_1_variance"]["factor_b"][tag] = compact_preds(rec["test_predictions"])
        fb_summary[tag] = {
            "prompt_chars": rec["prompt_chars"],
            "val_acc": rec["val_acc"],
            "val_f1": rec["val_f1"],
            "test_acc": rec["test_acc"],
            "test_f1": rec["test_f1"],
        }
        fb_accs.append(rec["test_acc"])
        fb_chars.append(rec["prompt_chars"])

    fa_sd = statistics.stdev(fa_stoch_accs)
    fb_sd = statistics.stdev(fb_accs)
    val_stability, val_preds_v2 = compute_val_winner_stability(e21)
    exp_2_1_out = {
        "language": "en",
        "n_per_factor": len(fa_stoch_accs),
        "n_total_evo_errors": e21["n_total_evo_errors"],
        "factor_a_rewrite_stochasticity": {
            "deterministic_ref": fa_summary.get("fixed8_t0"),
            "n_stochastic": len(fa_stoch_accs),
            "mean_test_acc": round(statistics.mean(fa_stoch_accs), 4),
            "sd_test_acc": round(fa_sd, 4),
            "min_test_acc": round(min(fa_stoch_accs), 4),
            "max_test_acc": round(max(fa_stoch_accs), 4),
            "mean_prompt_chars": round(statistics.mean(fa_stoch_chars), 1),
            "runs": fa_summary,
        },
        "factor_b_error_sampling": {
            "n_samples": len(fb_accs),
            "mean_test_acc": round(statistics.mean(fb_accs), 4),
            "sd_test_acc": round(fb_sd, 4),
            "min_test_acc": round(min(fb_accs), 4),
            "max_test_acc": round(max(fb_accs), 4),
            "mean_prompt_chars": round(statistics.mean(fb_chars), 1),
            "runs": fb_summary,
        },
        "variance_ratio_b_over_a": round((fb_sd**2) / (fa_sd**2), 2),
        "best_of_k_factor_a": e21["best_of_k_factor_a"],
        "best_of_k_factor_b": e21["best_of_k_factor_b"],
        "best_of_k_combined": e21["best_of_k_combined"],
        "validation_winner_stability": val_stability,
    }

    # --- Exp 2.2: Self-Reflection ---
    exp_2_2_out: dict = {}
    for lang in ("en", "pt"):
        base_p = p1_preds[lang]["baseline"]
        hd_ps = [p1_preds[lang]["arm_d"][sd] for sd in ("42", "43", "44")]
        sr_ps = []
        seeds_out: dict = {}
        for sd, hd_p in zip(("42", "43", "44"), hd_ps):
            rec = state["exp_2_2_self_reflect"][lang][sd]
            cp = compact_preds(rec["test_predictions"])
            test_preds_v2["exp_2_2_self_reflect"][lang][sd] = cp
            sr_ps.append(cp)
            seeds_out[sd] = {
                "prompt_chars": rec["prompt_chars"],
                "val_metrics": rec["val_metrics"],
                "test_metrics": rec["test_metrics"],
                "diagnosis": rec["diagnosis"],
                "prompt_blocks": rec["prompt_blocks"],
                "vs_baseline": paired_comparison(base_p, cp, seed=int(sd)),
                "vs_helium_arm_d": paired_comparison(hd_p, cp, seed=int(sd)),
            }
        accs = [seeds_out[sd]["test_metrics"]["accuracy"] for sd in ("42", "43", "44")]
        f1s = [seeds_out[sd]["test_metrics"]["macro_f1"] for sd in ("42", "43", "44")]
        chars = [seeds_out[sd]["prompt_chars"] for sd in ("42", "43", "44")]
        exp_2_2_out[lang] = {
            "summary": {
                "mean_test_acc": round(statistics.mean(accs), 4),
                "mean_test_f1": round(statistics.mean(f1s), 4),
                "mean_prompt_chars": round(statistics.mean(chars), 1),
                "pooled_vs_baseline": mean_paired_bootstrap([base_p] * 3, sr_ps),
                "pooled_vs_helium_arm_d": mean_paired_bootstrap(hd_ps, sr_ps),
            },
            "seeds": seeds_out,
        }

    # --- Exp 2.3: Cross-Model Portability (Model Swap) ---
    e23 = state["exp_2_3_model_swap"]
    exp_2_3_out: dict = {
        "alt_model": e23["alt_model"],
        "alt_thinking_level": e23["alt_thinking_level"],
        "split": e23["split"],
    }
    for lang in ("en", "pt"):
        b_p = compact_preds(e23[lang]["baseline_predictions"])
        test_preds_v2["exp_2_3_model_swap"][lang]["baseline"] = b_p
        test_preds_v2["exp_2_3_model_swap"][lang]["arm_d"] = {}
        d_ps = []
        seeds_out = {}
        for sd in ("42", "43", "44"):
            rec = e23[lang]["arm_d"][sd]
            dp = compact_preds(rec["predictions"])
            test_preds_v2["exp_2_3_model_swap"][lang]["arm_d"][sd] = dp
            d_ps.append(dp)
            seeds_out[sd] = {
                "metrics": rec["metrics"],
                "vs_baseline": rec["vs_baseline"],
            }
        accs = [seeds_out[sd]["metrics"]["accuracy"] for sd in ("42", "43", "44")]
        f1s = [seeds_out[sd]["metrics"]["macro_f1"] for sd in ("42", "43", "44")]
        exp_2_3_out[lang] = {
            "baseline": e23[lang]["baseline"],
            "summary": {
                "mean_test_acc": round(statistics.mean(accs), 4),
                "mean_test_f1": round(statistics.mean(f1s), 4),
                "pooled_arm_d_vs_baseline": mean_paired_bootstrap([b_p] * 3, d_ps),
            },
            "arm_d": seeds_out,
        }

    # --- Exp 2.4: Dirty vs Clean Labels ---
    exp_2_4_out: dict = {
        "swapped_rows_by_draft_intent": swap_intent_counts(),
    }
    for lang in ("en", "pt"):
        base_p = p1_preds[lang]["baseline"]
        cd_ps = [p1_preds[lang]["arm_d"][sd] for sd in ("42", "43", "44")]
        dd_ps = []
        seeds_out = {}
        for sd, cd_p in zip(("42", "43", "44"), cd_ps):
            rec = state["exp_2_4_dirty_labels"][lang][sd]
            dp = compact_preds(rec["test_predictions"])
            test_preds_v2["exp_2_4_dirty_labels"][lang][sd] = dp
            dd_ps.append(dp)
            seeds_out[sd] = {
                "n_draft_fold0_errors": rec["n_draft_fold0_errors"],
                "prompt_chars": rec["prompt_chars"],
                "val_metrics": rec["val_metrics"],
                "test_metrics": rec["test_metrics"],
                "diagnosis": rec["diagnosis"],
                "prompt_blocks": rec["prompt_blocks"],
                "dirty_vs_baseline": paired_comparison(base_p, dp, seed=int(sd)),
                "clean_vs_dirty": paired_comparison(dp, cd_p, seed=int(sd)),
            }
        accs = [seeds_out[sd]["test_metrics"]["accuracy"] for sd in ("42", "43", "44")]
        f1s = [seeds_out[sd]["test_metrics"]["macro_f1"] for sd in ("42", "43", "44")]
        chars = [seeds_out[sd]["prompt_chars"] for sd in ("42", "43", "44")]
        exp_2_4_out[lang] = {
            "summary": {
                "mean_test_acc": round(statistics.mean(accs), 4),
                "mean_test_f1": round(statistics.mean(f1s), 4),
                "mean_prompt_chars": round(statistics.mean(chars), 1),
                "pooled_dirty_vs_baseline": mean_paired_bootstrap([base_p] * 3, dd_ps),
                "pooled_clean_vs_dirty": mean_paired_bootstrap(dd_ps, cd_ps),
            },
            "top_error_pairs_dirty_arm_d": top_error_pairs(dd_ps, top_k=10),
            "top_error_pairs_clean_arm_d": top_error_pairs(cd_ps, top_k=10),
            "seeds": seeds_out,
        }

    # --- Exp 2.5: Production Abstention & Calibration ---
    e25 = state["exp_2_5_abstention"]
    exp_2_5_out: dict = {"split": e25["split"]}
    for lang in ("en", "pt"):
        test_preds_v2["exp_2_5_abstention"][lang]["baseline"] = compact_calibrated_preds(
            e25[lang]["baseline_predictions"]
        )
        test_preds_v2["exp_2_5_abstention"][lang]["arm_d"] = {}
        seeds_out = {}
        for sd in ("42", "43", "44"):
            rec = e25[lang]["arm_d"][sd]
            test_preds_v2["exp_2_5_abstention"][lang]["arm_d"][sd] = compact_calibrated_preds(
                rec["predictions"]
            )
            seeds_out[sd] = rec["abstention_metrics"]

        def _mean_nested(path: tuple[str, ...], *, _seeds: dict = seeds_out) -> float:
            vals = []
            for sd in ("42", "43", "44"):
                cur = _seeds[sd]
                for key in path:
                    cur = cur[key]
                vals.append(float(cur))
            return round(statistics.mean(vals), 4)

        exp_2_5_out[lang] = {
            "baseline": e25[lang]["baseline"],
            "arm_d_mean": {
                "forced_top1_accuracy": _mean_nested(("forced_top1_accuracy",)),
                "top2_recall": _mean_nested(("top2_recall",)),
                "forced_routing_costs": {
                    "cost_err_3x": _mean_nested(("forced_routing_costs", "cost_err_3x")),
                    "cost_err_5x": _mean_nested(("forced_routing_costs", "cost_err_5x")),
                },
                "policy_high_conf_only": {
                    "coverage": _mean_nested(("policy_high_conf_only", "coverage")),
                    "selective_accuracy": _mean_nested(("policy_high_conf_only", "selective_accuracy")),
                    "escalated_top2_recall": _mean_nested(("policy_high_conf_only", "escalated_top2_recall")),
                    "cost_err_3x": _mean_nested(("policy_high_conf_only", "cost_err_3x")),
                    "cost_err_5x": _mean_nested(("policy_high_conf_only", "cost_err_5x")),
                },
                "policy_should_escalate": {
                    "coverage": _mean_nested(("policy_should_escalate", "coverage")),
                    "selective_accuracy": _mean_nested(("policy_should_escalate", "selective_accuracy")),
                    "escalated_top2_recall": _mean_nested(("policy_should_escalate", "escalated_top2_recall")),
                    "cost_err_3x": _mean_nested(("policy_should_escalate", "cost_err_3x")),
                    "cost_err_5x": _mean_nested(("policy_should_escalate", "cost_err_5x")),
                },
            },
            "arm_d_seeds": seeds_out,
        }

    summary_v2 = {
        "models": {
            "default_classifier": "gemini-3.8-flash",
            "default_classifier_thinking_level": "LOW",
            "default_optimizer": "gemini-helium",
            "self_reflect_optimizer": "gemini-3.8-flash",
            "alt_classifier_model_swap": e23["alt_model"],
            "alt_classifier_thinking_level": e23["alt_thinking_level"],
        },
        "spend_usd": {
            "phase_1_usd": phase1_usd,
            "phase_2_usd": phase2_usd,
            "cumulative_project_usd": cumulative_usd,
        },
        "exp_2_1_variance": exp_2_1_out,
        "exp_2_2_self_reflect": exp_2_2_out,
        "exp_2_3_model_swap": exp_2_3_out,
        "exp_2_4_dirty_labels": exp_2_4_out,
        "exp_2_5_abstention": exp_2_5_out,
    }

    (RESULTS_DIR / "summary_v2.json").write_text(
        json.dumps(summary_v2, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (RESULTS_DIR / "test_predictions_v2.json").write_text(
        json.dumps(test_preds_v2, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (RESULTS_DIR / "val_predictions_v2.json").write_text(
        json.dumps(val_preds_v2, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Exported sanitized Phase 2 results to", RESULTS_DIR)
    print(
        f"Spend: Phase 1 = ${phase1_usd:.2f}, Phase 2 = ${phase2_usd:.2f}, "
        f"Cumulative = ${cumulative_usd:.2f}"
    )


if __name__ == "__main__":
    main()
