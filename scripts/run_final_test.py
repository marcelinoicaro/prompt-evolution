"""Final ONCE-ONLY evaluation on test.csv (479 examples) — Protocol rule #3.

Evaluates:
- Arm A (hand-written baseline) in EN and PT-BR
- Arm B (blind EvoPrompt) final selected prompts across all 3 seeds (EN & PT-BR)
- Arm C (reflective GEPA) final selected prompts across all 3 seeds (EN & PT-BR)
- Best cross-language Reflective prompts (EN->PT and PT->EN, seed with highest val score)

Usage:
    uv run python scripts/run_final_test.py --allow-test --workers 8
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
from prompt_evolution.metrics import paired_comparison
from prompt_evolution.prompts import PromptIndividual, get_baseline_prompt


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
    parser = argparse.ArgumentParser(description="Once-only official evaluation on test.csv.")
    parser.add_argument("--allow-test", action="store_true", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-usd", type=float, default=14.0)
    args = parser.parse_args()

    settings = load_settings()
    suite_reports = load_main_suite_reports(args.seeds)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    budget = BudgetTracker(
        ledger_path=settings.ledger_path,
        total_budget_usd=settings.total_budget_usd,
        run_budget_usd=args.max_usd,
        run_id=f"final_test_{run_id}",
    )
    client = VertexGeminiClient(settings=settings, budget=budget)

    results: dict[str, dict] = {"en": {}, "pt": {}}

    for lang in ("en", "pt"):
        lang_typed: Language = lang
        print(f"\n================ FINAL TEST.CSV ({lang.upper()}, 479 examples) ================", flush=True)

        # Arm A: Baseline
        base_rep = evaluate_prompt(
            prompt=get_baseline_prompt(lang_typed),
            lang=lang_typed,
            split="test",
            settings=settings,
            budget=budget,
            client=client,
            max_workers=args.workers,
            use_cache=True,
            allow_test=args.allow_test,
            seed=42,
            save_report=False,
            arm="baseline_test",
        )
        results[lang]["baseline"] = base_rep
        bm = base_rep["metrics"]
        print(
            f"  [A. Baseline] acc={bm['accuracy']:.2%} CI95={bm['accuracy_ci95']} "
            f"F1={bm['macro_f1']:.4f} ({base_rep['prompt_chars']}c)",
            flush=True,
        )

        # Arms B and C across all seeds
        for arm in ("blind", "reflective"):
            results[lang][arm] = {}
            accs: list[float] = []
            f1s: list[float] = []
            for seed in args.seeds:
                sel = suite_reports[(arm, lang, seed)]["selected_prompt"]
                prompt = PromptIndividual(**sel["prompt_blocks"])
                rep = evaluate_prompt(
                    prompt=prompt,
                    lang=lang_typed,
                    split="test",
                    settings=settings,
                    budget=budget,
                    client=client,
                    max_workers=args.workers,
                    use_cache=True,
                    allow_test=args.allow_test,
                    seed=seed,
                    save_report=False,
                    arm=f"{arm}_test_s{seed}",
                )
                results[lang][arm][str(seed)] = rep
                m = rep["metrics"]
                accs.append(m["accuracy"])
                f1s.append(m["macro_f1"])
                print(
                    f"  [{arm.upper()} s{seed}] acc={m['accuracy']:.2%} CI95={m['accuracy_ci95']} "
                    f"F1={m['macro_f1']:.4f} ({rep['prompt_chars']}c) | "
                    f"val_acc was {sel['val_accuracy']:.2%}",
                    flush=True,
                )
            print(
                f"  [{arm.upper()} MEAN ({len(accs)} seeds)] "
                f"acc={sum(accs)/len(accs):.2%} | F1={sum(f1s)/len(f1s):.4f}",
                flush=True,
            )

        # Paired comparisons per seed (Reflective vs Blind, Reflective vs Baseline, Blind vs Baseline)
        print(f"\n  Paired comparisons on {lang.upper()} test.csv (479 examples):", flush=True)
        comparisons: dict[str, dict] = {}
        for seed in args.seeds:
            pb = results[lang]["blind"][str(seed)]["predictions"]
            pc = results[lang]["reflective"][str(seed)]["predictions"]
            pa = results[lang]["baseline"]["predictions"]
            cmp_cb = paired_comparison(pb, pc, seed=seed)
            cmp_ca = paired_comparison(pa, pc, seed=seed)
            cmp_ba = paired_comparison(pa, pb, seed=seed)
            comparisons[str(seed)] = {
                "reflective_vs_blind": cmp_cb,
                "reflective_vs_baseline": cmp_ca,
                "blind_vs_baseline": cmp_ba,
            }
            print(
                f"    seed={seed} C vs B: {cmp_cb['delta_b_minus_a']:+.2%} "
                f"CI95={cmp_cb['bootstrap_ci95']} (C_only={cmp_cb['discordant_b_only']}, "
                f"B_only={cmp_cb['discordant_a_only']}, McNemar p={cmp_cb['mcnemar_exact_p']:.4f})",
                flush=True,
            )
            print(
                f"    seed={seed} C vs A: {cmp_ca['delta_b_minus_a']:+.2%} "
                f"CI95={cmp_ca['bootstrap_ci95']} (C_only={cmp_ca['discordant_b_only']}, "
                f"A_only={cmp_ca['discordant_a_only']}, McNemar p={cmp_ca['mcnemar_exact_p']:.4f})",
                flush=True,
            )
        results[lang]["comparisons"] = comparisons

    # Cross-language test using the best validation seed per language
    cross_test: dict[str, dict] = {}
    for src_lang, tgt_lang in (("en", "pt"), ("pt", "en")):
        best_seed = max(
            args.seeds,
            key=lambda s: suite_reports[("reflective", src_lang, s)]["selected_prompt"]["val_accuracy"],
        )
        sel = suite_reports[("reflective", src_lang, best_seed)]["selected_prompt"]
        prompt = PromptIndividual(**sel["prompt_blocks"])
        rep = evaluate_prompt(
            prompt=prompt,
            lang=tgt_lang,  # type: ignore[arg-type]
            split="test",
            settings=settings,
            budget=budget,
            client=client,
            max_workers=args.workers,
            use_cache=True,
            allow_test=args.allow_test,
            seed=best_seed,
            save_report=False,
            arm=f"cross_{src_lang}_to_{tgt_lang}_test",
        )
        m = rep["metrics"]
        cross_test[f"{src_lang}_to_{tgt_lang}"] = {
            "source_seed": best_seed,
            "accuracy": m["accuracy"],
            "ci95": m["accuracy_ci95"],
            "macro_f1": m["macro_f1"],
            "prompt_chars": rep["prompt_chars"],
            "metrics": m,
        }
        print(
            f"\n  [Cross {src_lang.upper()}->{tgt_lang.upper()} test, from s{best_seed}] "
            f"acc={m['accuracy']:.2%} CI95={m['accuracy_ci95']} F1={m['macro_f1']:.4f}",
            flush=True,
        )

    out_path = RUNS_DIR / f"{run_id}_final_test_results.json"
    out_path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "seeds": args.seeds,
                "results": results,
                "cross_language_test": cross_test,
                "budget": budget.summary(),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    b = budget.summary()
    print(
        f"\nFinal test.csv complete! Run cost=${b['run_usd']:.4f} | "
        f"Project total=${b['cumulative_project_usd']:.4f} / ${settings.total_budget_usd:.2f}"
    )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
