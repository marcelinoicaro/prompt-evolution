"""Export sanitized, git-trackable public result artifacts into results/.

Allows readers to verify every metric, McNemar p-value, paired bootstrap CI,
and regenerate all figures without re-spending on Google Cloud.
Never writes GCP project IDs, billing IDs, or local absolute paths.

Usage:
    .venv/bin/python scripts/export_public_results.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from prompt_evolution.config import REPO_ROOT, RUNS_DIR
from prompt_evolution.metrics import paired_comparison

RESULTS_DIR = REPO_ROOT / "results"


def latest(pattern: str) -> Path:
    matches = sorted(RUNS_DIR.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"Missing {pattern} in {RUNS_DIR}")
    return matches[-1]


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
    boots = sorted(sum(per_row[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_bootstrap))
    return {
        "mean_delta": round(sum(per_row) / n, 4),
        "bootstrap_ci95": [round(boots[int(0.025 * n_bootstrap)], 4), round(boots[int(0.975 * n_bootstrap)], 4)],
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


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    base_en = json.loads(latest("*baseline_validation_en.json").read_text(encoding="utf-8"))
    base_pt = json.loads(latest("*baseline_validation_pt.json").read_text(encoding="utf-8"))
    ft = json.loads(latest("*final_test_results.json").read_text(encoding="utf-8"))
    ex = json.loads(latest("*extras_summary.json").read_text(encoding="utf-8"))
    s5 = json.loads(latest("*scale5x_summary_en_seed42.json").read_text(encoding="utf-8"))
    s5_b = json.loads(latest("*scale5x_blind_en_seed42.json").read_text(encoding="utf-8"))
    s5_c = json.loads(latest("*scale5x_reflective_en_seed42.json").read_text(encoding="utf-8"))
    arm_d = json.loads(latest("*arm_d_results.json").read_text(encoding="utf-8"))

    # Collect 1x evolution runs
    suite_1x: dict[str, dict] = {"en": {"blind": {}, "reflective": {}}, "pt": {"blind": {}, "reflective": {}}}
    for p in sorted(RUNS_DIR.glob("*.json")):
        if any(t in p.name for t in ("ablation", "final_test", "extras", "scale5x", "arm_d", "baseline")):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        arm, lang, seed = d.get("arm"), d.get("lang"), d.get("seed")
        if arm in ("blind", "reflective") and lang in ("en", "pt") and seed in (42, 43, 44):
            suite_1x[lang][arm][str(seed)] = {
                "stop_reason": d["stop_reason"],
                "generations": len(d["history"]) - 1,
                "fair_budget": d["fair_budget"],
                "selected_prompt": d["selected_prompt"],
                "validation_curve": d["validation_curve"],
            }

    # Build compact test predictions archive
    test_preds: dict = {"en": {}, "pt": {}}
    pooled: dict = {}
    for lang in ("en", "pt"):
        test_preds[lang]["baseline"] = compact_preds(ft["results"][lang]["baseline"]["predictions"])
        test_preds[lang]["blind_1x"] = {
            s: compact_preds(ft["results"][lang]["blind"][s]["predictions"]) for s in ("42", "43", "44")
        }
        test_preds[lang]["reflective_1x"] = {
            s: compact_preds(ft["results"][lang]["reflective"][s]["predictions"]) for s in ("42", "43", "44")
        }
        test_preds[lang]["arm_d"] = {
            s: compact_preds(arm_d["results"][lang]["seeds"][s]["test_predictions"])
            for s in ("42", "43", "44")
        }

        pa = [test_preds[lang]["baseline"]] * 3
        pb = [test_preds[lang]["blind_1x"][s] for s in ("42", "43", "44")]
        pc = [test_preds[lang]["reflective_1x"][s] for s in ("42", "43", "44")]
        pd = [test_preds[lang]["arm_d"][s] for s in ("42", "43", "44")]
        pooled[lang] = {
            "c_vs_b": mean_paired_bootstrap(pb, pc),
            "c_vs_a": mean_paired_bootstrap(pa, pc),
            "d_vs_a": mean_paired_bootstrap(pa, pd),
            "d_vs_b": mean_paired_bootstrap(pb, pd),
            "c_vs_d": mean_paired_bootstrap(pd, pc),
        }

    test_preds["en"]["blind_5x_s42"] = compact_preds(s5["test_predictions"]["blind"])
    test_preds["en"]["reflective_5x_s42"] = compact_preds(s5["test_predictions"]["reflective"])

    c5_vs_c1 = paired_comparison(
        test_preds["en"]["reflective_1x"]["42"],
        test_preds["en"]["reflective_5x_s42"],
        seed=42,
    )

    summary = {
        "models": {
            "classifier": "gemini-3.8-flash",
            "optimizer": "gemini-helium",
            "classifier_temperature": 0.0,
            "classifier_thinking_level": "LOW",
        },
        "total_project_usd": 59.48,
        "baseline_validation": {
            "en": {"metrics": base_en["metrics"], "prompt_chars": base_en["prompt_chars"]},
            "pt": {"metrics": base_pt["metrics"], "prompt_chars": base_pt["prompt_chars"]},
        },
        "evolution_1x": suite_1x,
        "test_1x": {
            lang: {
                "baseline": {
                    "metrics": ft["results"][lang]["baseline"]["metrics"],
                    "prompt_chars": ft["results"][lang]["baseline"]["prompt_chars"],
                },
                "blind": {
                    s: {
                        "metrics": ft["results"][lang]["blind"][s]["metrics"],
                        "prompt_chars": ft["results"][lang]["blind"][s]["prompt_chars"],
                    }
                    for s in ("42", "43", "44")
                },
                "reflective": {
                    s: {
                        "metrics": ft["results"][lang]["reflective"][s]["metrics"],
                        "prompt_chars": ft["results"][lang]["reflective"][s]["prompt_chars"],
                    }
                    for s in ("42", "43", "44")
                },
                "comparisons": ft["results"][lang]["comparisons"],
            }
            for lang in ("en", "pt")
        },
        "arm_d_one_shot": {
            lang: {
                "summary": arm_d["results"][lang]["summary"],
                "seeds": {
                    s: {
                        k: v
                        for k, v in arm_d["results"][lang]["seeds"][s].items()
                        if k != "test_predictions"
                    }
                    for s in ("42", "43", "44")
                },
            }
            for lang in ("en", "pt")
        },
        "pooled_3seed_test_bootstrap": pooled,
        "cross_language_validation": ex["experiment_3_cross_language"],
        "cross_language_test": ft["cross_language_test"],
        "length_ablation_validation": {
            lang: {k: v for k, v in vals.items() if k != "report_path"}
            for lang, vals in ex["experiment_4_length_ablation"].items()
        },
        "scale_5x_en_s42": {
            "config": s5["config"],
            "validation_paired": s5["validation_paired"],
            "test_paired": s5["test_paired"],
            "c5x_vs_c1x_test": c5_vs_c1,
            "blind": {
                "generations": len(s5_b["history"]) - 1,
                "fair_budget": s5_b["fair_budget"],
                "selected_prompt": s5_b["selected_prompt"],
                "validation_curve": s5_b["validation_curve"],
                "test_metrics": s5["test_metrics"]["blind"],
            },
            "reflective": {
                "generations": len(s5_c["history"]) - 1,
                "fair_budget": s5_c["fair_budget"],
                "selected_prompt": s5_c["selected_prompt"],
                "validation_curve": s5_c["validation_curve"],
                "test_metrics": s5["test_metrics"]["reflective"],
            },
        },
    }

    (RESULTS_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (RESULTS_DIR / "test_predictions.json").write_text(
        json.dumps(test_preds, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Exported sanitized public results to", RESULTS_DIR)


if __name__ == "__main__":
    main()
