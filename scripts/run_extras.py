"""Run Experiment 3 (cross-language transfer) and Experiment 4 (length-penalty ablation).

All evaluations here use evolution.csv / validation.csv only (never test.csv).

Usage:
    uv run python scripts/run_extras.py --workers 8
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
from prompt_evolution.evolution import EvolutionConfig, run_evolution
from prompt_evolution.prompts import PromptIndividual


def load_main_suite_reports(seeds: list[int]) -> dict[tuple[str, str, int], dict]:
    found: dict[tuple[str, str, int], dict] = {}
    for path in sorted(RUNS_DIR.glob("*.json")):
        if any(
            tag in path.name
            for tag in ("ablation", "final_test", "extras", "scale5x", "arm_d")
        ):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        arm, lang, seed = data.get("arm"), data.get("lang"), data.get("seed")
        if (
            arm in ("blind", "reflective")
            and lang in ("en", "pt")
            and seed in seeds
            and data.get("selected_prompt") is not None
        ):
            found[(arm, lang, seed)] = data
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiments 3 and 4 on validation.csv.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--ablation-seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-usd", type=float, default=6.0)
    args = parser.parse_args()

    settings = load_settings()
    suite_reports = load_main_suite_reports(args.seeds)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    budget = BudgetTracker(
        ledger_path=settings.ledger_path,
        total_budget_usd=settings.total_budget_usd,
        run_budget_usd=args.max_usd,
        run_id=f"extras_{run_id}",
    )
    client = VertexGeminiClient(settings=settings, budget=budget)

    # --- Experiment 3: Cross-language transfer on validation.csv ---
    print("=== Experiment 3: Cross-language transfer (Reflective prompts on validation.csv) ===", flush=True)
    cross_results: list[dict] = []
    directions: list[tuple[Language, Language]] = [("en", "pt"), ("pt", "en")]
    for src_lang, tgt_lang in directions:
        accs_cross: list[float] = []
        accs_native: list[float] = []
        for seed in args.seeds:
            src_rep = suite_reports[("reflective", src_lang, seed)]
            tgt_rep = suite_reports[("reflective", tgt_lang, seed)]
            prompt = PromptIndividual(**src_rep["selected_prompt"]["prompt_blocks"])
            rep = evaluate_prompt(
                prompt=prompt,
                lang=tgt_lang,
                split="validation",
                settings=settings,
                budget=budget,
                client=client,
                max_workers=args.workers,
                use_cache=True,
                seed=seed,
                save_report=False,
                arm=f"cross_{src_lang}_to_{tgt_lang}",
            )
            cross_acc = rep["metrics"]["accuracy"]
            cross_f1 = rep["metrics"]["macro_f1"]
            native_acc = tgt_rep["selected_prompt"]["val_accuracy"]
            accs_cross.append(cross_acc)
            accs_native.append(native_acc)
            cross_results.append(
                {
                    "src_lang": src_lang,
                    "tgt_lang": tgt_lang,
                    "seed": seed,
                    "cross_val_accuracy": cross_acc,
                    "cross_val_macro_f1": cross_f1,
                    "native_val_accuracy": native_acc,
                    "delta_cross_minus_native": round(cross_acc - native_acc, 4),
                    "prompt_chars": rep["prompt_chars"],
                }
            )
            print(
                f"  {src_lang.upper()}->{tgt_lang.upper()} seed={seed}: "
                f"cross={cross_acc:.2%} (F1={cross_f1:.4f}) vs native={native_acc:.2%} "
                f"(delta={cross_acc - native_acc:+.2%})",
                flush=True,
            )
        mean_c = sum(accs_cross) / len(accs_cross)
        mean_n = sum(accs_native) / len(accs_native)
        print(
            f"  MEAN {src_lang.upper()}->{tgt_lang.upper()}: "
            f"cross={mean_c:.2%} vs native={mean_n:.2%} (delta={mean_c - mean_n:+.2%})",
            flush=True,
        )

    # --- Experiment 4: Length-penalty ablation (length_penalty=0.0, concise_hint=False) ---
    print(
        f"\n=== Experiment 4: Length-penalty ablation (Reflective, seed={args.ablation_seed}) ===",
        flush=True,
    )
    ablation_results: dict[str, dict] = {}
    for lang in ("en", "pt"):
        lang_typed: Language = lang
        with_pen = suite_reports[("reflective", lang, args.ablation_seed)]["selected_prompt"]
        cfg = EvolutionConfig(
            arm="reflective",
            lang=lang_typed,
            seed=args.ablation_seed,
            population_size=8,
            max_generations=6,
            elitism=2,
            minibatch_per_intent=5,
            max_fair_tokens=750_000,
            length_penalty=0.0,
            concise_hint=False,
            workers=args.workers,
            eval_val_checkpoints=True,
            top_k_final_validation=2,
        )
        rep = run_evolution(
            config=cfg,
            settings=settings,
            budget=budget,
            client=client,
            save_report=False,
        )
        ab_path = RUNS_DIR / f"{run_id}_ablation_nopenalty_{lang}_seed{args.ablation_seed}.json"
        ab_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        no_pen = rep["selected_prompt"]
        ablation_results[lang] = {
            "seed": args.ablation_seed,
            "with_penalty_val_acc": with_pen["val_accuracy"],
            "with_penalty_val_f1": with_pen["val_macro_f1"],
            "with_penalty_chars": with_pen["prompt_chars"],
            "no_penalty_val_acc": no_pen["val_accuracy"],
            "no_penalty_val_f1": no_pen["val_macro_f1"],
            "no_penalty_chars": no_pen["prompt_chars"],
            "fair_tokens": rep["fair_budget"]["fair_total_tokens"],
            "report_path": str(ab_path),
        }
        print(
            f"  {lang.upper()}: with_penalty={with_pen['val_accuracy']:.2%} ({with_pen['prompt_chars']} chars) "
            f"| no_penalty={no_pen['val_accuracy']:.2%} ({no_pen['prompt_chars']} chars) "
            f"| delta_acc={no_pen['val_accuracy'] - with_pen['val_accuracy']:+.2%}, "
            f"delta_chars={no_pen['prompt_chars'] - with_pen['prompt_chars']:+d}",
            flush=True,
        )

    out_summary = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_3_cross_language": cross_results,
        "experiment_4_length_ablation": ablation_results,
        "budget": budget.summary(),
    }
    summary_path = RUNS_DIR / f"{run_id}_extras_summary.json"
    summary_path.write_text(json.dumps(out_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    b = budget.summary()
    print(
        f"\nExtras complete! Run cost=${b['run_usd']:.4f} | "
        f"Project total=${b['cumulative_project_usd']:.4f} / ${settings.total_budget_usd:.2f}"
    )
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
