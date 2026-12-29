"""Experiment 5 (5x scale stress test): larger population, more generations, 5x token budget.

Tests whether blind evolution (Arm B) catches up to reflective evolution (Arm C) — or whether
longer evolution overfits — when given 5x the token budget (3,750,000 fair tokens per arm),
population=12, elitism=3, and up to 15 generations on one language.

Usage:
    uv run python scripts/run_scale5x.py --lang en --seed 42 --workers 10 --allow-test
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

from prompt_evolution.budget import BudgetTracker
from prompt_evolution.client import VertexGeminiClient
from prompt_evolution.config import RUNS_DIR, load_settings
from prompt_evolution.data import Language
from prompt_evolution.evaluate import evaluate_prompt
from prompt_evolution.evolution import Arm, EvolutionConfig, run_evolution
from prompt_evolution.metrics import paired_comparison
from prompt_evolution.prompts import PromptIndividual


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5x scale Arm B vs Arm C stress test.")
    parser.add_argument("--lang", choices=["en", "pt"], default="en")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pop-size", type=int, default=12)
    parser.add_argument("--generations", type=int, default=15)
    parser.add_argument("--elitism", type=int, default=3)
    parser.add_argument("--minibatch-per-intent", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=3_750_000)
    parser.add_argument("--length-penalty", type=float, default=0.025)
    parser.add_argument("--top-k-val", type=int, default=3)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--max-usd", type=float, default=22.5)
    parser.add_argument("--allow-test", action="store_true")
    args = parser.parse_args()

    settings = load_settings()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    budget = BudgetTracker(
        ledger_path=settings.ledger_path,
        total_budget_usd=settings.total_budget_usd,
        run_budget_usd=args.max_usd,
        run_id=f"scale5x_{run_id}",
    )
    client = VertexGeminiClient(settings=settings, budget=budget)
    lang: Language = args.lang

    evo_reports: dict[str, dict] = {}
    arms: list[Arm] = ["blind", "reflective"]
    for arm in arms:
        print(
            f"\n=== [5x SCALE] START Arm {arm.upper()} ({lang.upper()}, seed={args.seed}, "
            f"pop={args.pop_size}, max_tokens={args.max_tokens}) ===",
            flush=True,
        )
        cfg = EvolutionConfig(
            arm=arm,
            lang=lang,
            seed=args.seed,
            population_size=args.pop_size,
            max_generations=args.generations,
            elitism=args.elitism,
            minibatch_per_intent=args.minibatch_per_intent,
            max_fair_tokens=args.max_tokens,
            length_penalty=args.length_penalty,
            workers=args.workers,
            eval_val_checkpoints=True,
            top_k_final_validation=args.top_k_val,
        )
        rep = run_evolution(
            config=cfg,
            settings=settings,
            budget=budget,
            client=client,
            save_report=False,
        )
        arm_path = RUNS_DIR / f"{run_id}_scale5x_{arm}_{lang}_seed{args.seed}.json"
        arm_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        rep["report_path"] = str(arm_path)
        evo_reports[arm] = rep

        fb = rep["fair_budget"]
        ab = budget.summary()
        sel = rep.get("selected_prompt") or {}
        print(
            f"=== [5x SCALE] DONE {arm.upper()}: gens={len(rep['history']) - 1} | "
            f"stop={rep['stop_reason']} | fair_tokens={fb['fair_total_tokens']} "
            f"(${fb['fair_usd']:.2f}) | val_acc={sel.get('val_accuracy', 0):.2%} "
            f"F1={sel.get('val_macro_f1', 0):.4f} chars={sel.get('prompt_chars', 0)} | "
            f"project=${ab['cumulative_project_usd']:.2f}/${settings.total_budget_usd:.2f} ===",
            flush=True,
        )

    # Validation paired comparison (5x Reflective vs 5x Blind)
    val_cmp = None
    if (
        evo_reports["blind"].get("selected_validation_predictions")
        and evo_reports["reflective"].get("selected_validation_predictions")
    ):
        val_cmp = paired_comparison(
            evo_reports["blind"]["selected_validation_predictions"],
            evo_reports["reflective"]["selected_validation_predictions"],
            seed=args.seed,
        )
        print(
            f"\n[5x VAL PAIRED] Blind={val_cmp['acc_a']:.2%} vs Refl={val_cmp['acc_b']:.2%} | "
            f"delta={val_cmp['delta_b_minus_a']:+.2%} CI95={val_cmp['bootstrap_ci95']} "
            f"(C_only={val_cmp['discordant_b_only']}, B_only={val_cmp['discordant_a_only']}, "
            f"McNemar p={val_cmp['mcnemar_exact_p']:.4f})",
            flush=True,
        )

    # Final test.csv evaluation for both 5x winners
    test_reports: dict[str, dict] = {}
    test_cmp = None
    if args.allow_test:
        print(f"\n=== [5x SCALE] Evaluating winners on test.csv ({lang.upper()}, 479 rows) ===", flush=True)
        for arm in arms:
            sel = evo_reports[arm].get("selected_prompt")
            if not sel:
                continue
            prompt = PromptIndividual(**sel["prompt_blocks"])
            t_rep = evaluate_prompt(
                prompt=prompt,
                lang=lang,
                split="test",
                settings=settings,
                budget=budget,
                client=client,
                max_workers=args.workers,
                use_cache=True,
                allow_test=True,
                seed=args.seed,
                save_report=False,
                arm=f"scale5x_{arm}_test",
            )
            test_reports[arm] = t_rep
            m = t_rep["metrics"]
            print(
                f"  [5x {arm.upper()} TEST] acc={m['accuracy']:.2%} CI95={m['accuracy_ci95']} "
                f"F1={m['macro_f1']:.4f} ({t_rep['prompt_chars']}c) | "
                f"val was {sel['val_accuracy']:.2%}",
                flush=True,
            )
        if "blind" in test_reports and "reflective" in test_reports:
            test_cmp = paired_comparison(
                test_reports["blind"]["predictions"],
                test_reports["reflective"]["predictions"],
                seed=args.seed,
            )
            print(
                f"  [5x TEST PAIRED C vs B] delta={test_cmp['delta_b_minus_a']:+.2%} "
                f"CI95={test_cmp['bootstrap_ci95']} "
                f"(C_only={test_cmp['discordant_b_only']}, B_only={test_cmp['discordant_a_only']}, "
                f"McNemar p={test_cmp['mcnemar_exact_p']:.4f})",
                flush=True,
            )

    summary_path = RUNS_DIR / f"{run_id}_scale5x_summary_{lang}_seed{args.seed}.json"
    summary_path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "lang": lang,
                "seed": args.seed,
                "config": {
                    "pop_size": args.pop_size,
                    "generations": args.generations,
                    "elitism": args.elitism,
                    "max_tokens": args.max_tokens,
                    "length_penalty": args.length_penalty,
                },
                "validation_paired": val_cmp,
                "test_paired": test_cmp,
                "evolution_report_paths": {k: v["report_path"] for k, v in evo_reports.items()},
                "test_metrics": {k: v["metrics"] for k, v in test_reports.items()},
                "test_predictions": {k: v["predictions"] for k, v in test_reports.items()},
                "budget": budget.summary(),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    b = budget.summary()
    print(
        f"\n5x Scale complete! Run cost=${b['run_usd']:.4f} | "
        f"Project total=${b['cumulative_project_usd']:.4f} / ${settings.total_budget_usd:.2f}"
    )
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
