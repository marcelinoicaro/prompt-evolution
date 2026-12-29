"""Run Arm B (blind EvoPrompt) and/or Arm C (reflective GEPA) at equal token budget.

Usage:
    uv run python scripts/run_evolution.py --arm both --lang en --seed 42
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone

from prompt_evolution.budget import BudgetTracker
from prompt_evolution.client import VertexGeminiClient
from prompt_evolution.config import load_settings
from prompt_evolution.evolution import Arm, EvolutionConfig, run_evolution
from prompt_evolution.metrics import paired_comparison


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run blind (Arm B) and/or reflective (Arm C) prompt evolution."
    )
    parser.add_argument("--arm", choices=["blind", "reflective", "both"], default="both")
    parser.add_argument("--lang", choices=["en", "pt"], default="en")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pop-size", type=int, default=8)
    parser.add_argument("--generations", type=int, default=6)
    parser.add_argument("--elitism", type=int, default=2)
    parser.add_argument("--minibatch-per-intent", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=750_000)
    parser.add_argument("--length-penalty", type=float, default=0.025)
    parser.add_argument("--top-k-val", type=int, default=2)
    parser.add_argument("--max-usd", type=float, default=4.0, help="Hard per-run USD cap")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--no-val-checkpoints", action="store_true")
    parser.add_argument("--classifier-model", default=None)
    parser.add_argument("--optimizer-model", default=None)
    args = parser.parse_args()

    settings = load_settings()
    arms: list[Arm] = ["blind", "reflective"] if args.arm == "both" else [args.arm]
    reports: dict[str, dict] = {}

    for arm in arms:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        budget = BudgetTracker(
            ledger_path=settings.ledger_path,
            total_budget_usd=settings.total_budget_usd,
            run_budget_usd=args.max_usd,
            run_id=run_id,
        )
        client = VertexGeminiClient(settings=settings, budget=budget)
        cfg = EvolutionConfig(
            arm=arm,
            lang=args.lang,
            seed=args.seed,
            population_size=args.pop_size,
            max_generations=args.generations,
            elitism=args.elitism,
            minibatch_per_intent=args.minibatch_per_intent,
            max_fair_tokens=args.max_tokens,
            length_penalty=args.length_penalty,
            classifier_model=args.classifier_model,
            optimizer_model=args.optimizer_model,
            workers=args.workers,
            eval_val_checkpoints=not args.no_val_checkpoints,
            top_k_final_validation=args.top_k_val,
        )
        report = run_evolution(config=cfg, settings=settings, budget=budget, client=client)
        reports[arm] = report

        fb = report["fair_budget"]
        ab = report["actual_budget"]
        sel = report["selected_prompt"]
        print(f"\n=== Arm {arm.upper()} ({args.lang.upper()}, seed={args.seed}) ===")
        print(f"Stop reason     : {report['stop_reason']}")
        print(f"Generations     : {len(report['history']) - 1}")
        print(
            f"Fair budget     : total={fb['fair_total_tokens']} tokens "
            f"(cls={fb['fair_classifier_tokens']}, opt={fb['fair_optimizer_tokens']}), "
            f"est=${fb['fair_usd']:.4f}"
        )
        print(
            f"Actual GCP cost : run=${ab['run_usd']:.4f} | "
            f"project=${ab['cumulative_project_usd']:.4f} / ${settings.total_budget_usd:.2f}"
        )
        if sel:
            print(
                f"Selected prompt : val_acc={sel['val_accuracy']:.2%} "
                f"CI95={sel['val_ci95']}, val_f1={sel['val_macro_f1']:.4f}, "
                f"chars={sel['prompt_chars']} (origin={sel['origin']}, gen={sel['generation_created']})"
            )
        if report["validation_curve"]:
            print("Val trajectory  :")
            for pt in report["validation_curve"]:
                print(
                    f"  gen {pt['generation']}: tokens={pt['fair_total_tokens']:>7} | "
                    f"evo_acc={pt['evo_accuracy']:.2%} | val_acc={pt['val_accuracy']:.2%} "
                    f"({pt['prompt_chars']} chars, {pt['champion_origin']})"
                )
        if "report_path" in report:
            print(f"Report saved    : {report['report_path']}")

    if "blind" in reports and "reflective" in reports:
        pa = reports["blind"].get("selected_validation_predictions")
        pb = reports["reflective"].get("selected_validation_predictions")
        if pa and pb:
            cmp = paired_comparison(pa, pb, seed=args.seed)
            print("\n=== Paired Comparison on Validation (Reflective vs Blind) ===")
            print(
                f"Blind={cmp['acc_a']:.2%} vs Reflective={cmp['acc_b']:.2%} | "
                f"delta={cmp['delta_b_minus_a']:+.2%} (95% boot CI {cmp['bootstrap_ci95']}) | "
                f"discordant: blind_only={cmp['discordant_a_only']}, "
                f"refl_only={cmp['discordant_b_only']} | McNemar p={cmp['mcnemar_exact_p']:.4f}"
            )


if __name__ == "__main__":
    main()
