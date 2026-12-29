"""Run Arm D (one-shot reflection, NO population, NO evolution) across 3 seeds and 2 languages.

Tests whether a single reflective rewrite of the baseline prompt (reading up to 8 errors
from the same seed's evolution.csv fold 0) matches full reflective evolution (Arm C).

Usage:
    uv run python scripts/run_arm_d.py --allow-test --workers 10
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone

from prompt_evolution.budget import BudgetTracker
from prompt_evolution.client import VertexGeminiClient
from prompt_evolution.config import RUNS_DIR, load_settings
from prompt_evolution.data import Language, intent_labels, load_split
from prompt_evolution.evaluate import evaluate_prompt
from prompt_evolution.evolution import build_stratified_folds
from prompt_evolution.metrics import paired_comparison
from prompt_evolution.operators import mutate_reflective
from prompt_evolution.prompts import get_baseline_prompt


def load_final_test_report() -> dict:
    matches = sorted(RUNS_DIR.glob("*final_test_results.json"))
    if not matches:
        raise FileNotFoundError("Missing *final_test_results.json in runs/")
    return json.loads(matches[-1].read_text(encoding="utf-8"))


def mean_paired_bootstrap(
    preds_a_by_seed: list[list[dict]],
    preds_b_by_seed: list[list[dict]],
    *,
    n_bootstrap: int = 5000,
    seed: int = 42,
) -> dict:
    """Paired bootstrap 95% CI for the 3-seed mean accuracy difference (B - A) on fixed prompts."""
    row_ids = sorted({r["source_row"] for r in preds_a_by_seed[0]})
    n = len(row_ids)
    k = len(preds_a_by_seed)
    maps_a = [{r["source_row"]: int(bool(r["correct"])) for r in p} for p in preds_a_by_seed]
    maps_b = [{r["source_row"]: int(bool(r["correct"])) for r in p} for p in preds_b_by_seed]

    per_row_delta = [
        sum(maps_b[s][rid] - maps_a[s][rid] for s in range(k)) / k for rid in row_ids
    ]
    mean_delta = sum(per_row_delta) / n
    rng = random.Random(seed)
    boot = sorted(
        sum(per_row_delta[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_bootstrap)
    )
    return {
        "mean_delta_b_minus_a": round(mean_delta, 4),
        "bootstrap_ci95": [round(boot[int(0.025 * n_bootstrap)], 4), round(boot[int(0.975 * n_bootstrap)], 4)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Arm D (one-shot reflection, no evolution).")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--langs", choices=["en", "pt"], nargs="+", default=["en", "pt"])
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--max-usd", type=float, default=5.65)
    parser.add_argument("--allow-test", action="store_true", required=True)
    args = parser.parse_args()

    settings = load_settings()
    ft = load_final_test_report()
    evo_examples = load_split("evolution")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    budget = BudgetTracker(
        ledger_path=settings.ledger_path,
        total_budget_usd=settings.total_budget_usd,
        run_budget_usd=args.max_usd,
        run_id=f"arm_d_{run_id}",
    )
    client = VertexGeminiClient(settings=settings, budget=budget)

    results: dict[str, dict] = {}
    for lang_str in args.langs:
        lang: Language = lang_str
        labels = intent_labels(lang)
        baseline = get_baseline_prompt(lang)
        results[lang] = {"seeds": {}, "comparisons": {}}

        print(f"\n================ ARM D: 1-SHOT REFLECTION ({lang.upper()}) ================", flush=True)
        d_val_accs: list[float] = []
        d_test_accs: list[float] = []
        d_test_f1s: list[float] = []
        d_test_preds: list[list[dict]] = []
        c_test_preds: list[list[dict]] = []
        b_test_preds: list[list[dict]] = []
        a_test_preds = ft["results"][lang]["baseline"]["predictions"]

        for seed in args.seeds:
            rng = random.Random(seed)
            fold0 = build_stratified_folds(evo_examples, lang, seed, per_intent=5)[0]
            fold0_rows = {ex.source_row: ex for ex in fold0}

            # Evaluate baseline on fold 0 (already cached from Arm B/C gen 0 -> $0)
            evo_rep = evaluate_prompt(
                prompt=baseline,
                lang=lang,
                split="evolution",
                settings=settings,
                budget=budget,
                client=client,
                max_workers=args.workers,
                use_cache=True,
                seed=seed,
                save_report=False,
                arm="arm_d_base_evo",
            )
            errors = [
                {
                    "source_row": p["source_row"],
                    "text": fold0_rows[p["source_row"]].text(lang),
                    "true": p["true"],
                    "pred": p["pred"],
                }
                for p in evo_rep["predictions"]
                if p["source_row"] in fold0_rows and not p["correct"]
            ]
            err_sample = rng.sample(errors, k=min(8, len(errors)))

            # Single reflective rewrite (no population, no crossover, no generations)
            op = mutate_reflective(
                client=client,
                parent=baseline,
                errors=err_sample,
                lang=lang,
                labels=labels,
                model=settings.optimizer_model,
                concise_hint=True,
            )

            # Evaluate on validation.csv (120 rows) and test.csv (479 rows)
            val_rep = evaluate_prompt(
                prompt=op.prompt,
                lang=lang,
                split="validation",
                settings=settings,
                budget=budget,
                client=client,
                max_workers=args.workers,
                use_cache=True,
                seed=seed,
                save_report=False,
                arm=f"arm_d_val_s{seed}",
            )
            test_rep = evaluate_prompt(
                prompt=op.prompt,
                lang=lang,
                split="test",
                settings=settings,
                budget=budget,
                client=client,
                max_workers=args.workers,
                use_cache=True,
                allow_test=args.allow_test,
                seed=seed,
                save_report=False,
                arm=f"arm_d_test_s{seed}",
            )

            vm = val_rep["metrics"]
            tm = test_rep["metrics"]
            d_val_accs.append(vm["accuracy"])
            d_test_accs.append(tm["accuracy"])
            d_test_f1s.append(tm["macro_f1"])
            d_test_preds.append(test_rep["predictions"])

            pc = ft["results"][lang]["reflective"][str(seed)]["predictions"]
            pb = ft["results"][lang]["blind"][str(seed)]["predictions"]
            c_test_preds.append(pc)
            b_test_preds.append(pb)

            cmp_da = paired_comparison(a_test_preds, test_rep["predictions"], seed=seed)
            cmp_db = paired_comparison(pb, test_rep["predictions"], seed=seed)
            cmp_cd = paired_comparison(test_rep["predictions"], pc, seed=seed)

            results[lang]["seeds"][str(seed)] = {
                "n_fold0_errors": len(errors),
                "n_errors_shown": len(err_sample),
                "diagnosis": op.diagnosis,
                "optimizer_tokens": op.usage.total_tokens,
                "optimizer_usd": round(op.estimated_usd, 6),
                "prompt_blocks": op.prompt.to_dict(),
                "prompt_chars": test_rep["prompt_chars"],
                "prompt_words": test_rep["prompt_words"],
                "val_metrics": vm,
                "test_metrics": tm,
                "test_predictions": test_rep["predictions"],
                "comparisons": {
                    "d_vs_a": cmp_da,
                    "d_vs_b": cmp_db,
                    "c_vs_d": cmp_cd,
                },
            }

            print(
                f"  [D s{seed}] val={vm['accuracy']:.2%} (F1={vm['macro_f1']:.4f}) | "
                f"test={tm['accuracy']:.2%} CI95={tm['accuracy_ci95']} (F1={tm['macro_f1']:.4f}, "
                f"{test_rep['prompt_chars']}c, opt={op.usage.total_tokens}tok)",
                flush=True,
            )
            print(
                f"           D vs A: {cmp_da['delta_b_minus_a']:+.2%} (p={cmp_da['mcnemar_exact_p']:.4f}) | "
                f"D vs B: {cmp_db['delta_b_minus_a']:+.2%} (p={cmp_db['mcnemar_exact_p']:.4f}) | "
                f"C vs D: {cmp_cd['delta_b_minus_a']:+.2%} (p={cmp_cd['mcnemar_exact_p']:.4f})",
                flush=True,
            )

        mean_val = sum(d_val_accs) / len(d_val_accs)
        mean_test = sum(d_test_accs) / len(d_test_accs)
        mean_f1 = sum(d_test_f1s) / len(d_test_f1s)
        pooled_cd = mean_paired_bootstrap(d_test_preds, c_test_preds, seed=42)
        pooled_db = mean_paired_bootstrap(b_test_preds, d_test_preds, seed=42)
        pooled_da = mean_paired_bootstrap([a_test_preds] * len(args.seeds), d_test_preds, seed=42)
        results[lang]["summary"] = {
            "mean_val_accuracy": round(mean_val, 4),
            "mean_test_accuracy": round(mean_test, 4),
            "mean_test_macro_f1": round(mean_f1, 4),
            "pooled_d_vs_a": pooled_da,
            "pooled_d_vs_b": pooled_db,
            "pooled_c_vs_d": pooled_cd,
        }
        print(
            f"  [D MEAN ({len(d_test_accs)} seeds)] val={mean_val:.2%} | test={mean_test:.2%} "
            f"(F1={mean_f1:.4f}) | pooled D-A={pooled_da['mean_delta_b_minus_a']:+.2%} "
            f"{pooled_da['bootstrap_ci95']} | pooled C-D={pooled_cd['mean_delta_b_minus_a']:+.2%} "
            f"{pooled_cd['bootstrap_ci95']}",
            flush=True,
        )

    out_path = RUNS_DIR / f"{run_id}_arm_d_results.json"
    out_path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "seeds": args.seeds,
                "results": results,
                "budget": budget.summary(),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    b = budget.summary()
    print(
        f"\nArm D complete! Run cost=${b['run_usd']:.4f} | "
        f"Project total=${b['cumulative_project_usd']:.4f} / ${settings.total_budget_usd:.2f}"
    )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
