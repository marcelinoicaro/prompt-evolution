"""Run the full multi-seed, bilingual Arm B vs Arm C suite with automatic resume.

Automatically skips any (arm, lang, seed) that already has a completed report in runs/.
Uses a single shared thread-safe BudgetTracker so concurrent language streams safely
share the project's hard USD cap.

Usage:
    uv run python scripts/run_suite.py --seeds 42 43 44 --langs en pt
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

from prompt_evolution.budget import BudgetTracker
from prompt_evolution.client import VertexGeminiClient
from prompt_evolution.config import RUNS_DIR, load_settings
from prompt_evolution.data import Language
from prompt_evolution.evolution import Arm, EvolutionConfig, run_evolution
from prompt_evolution.metrics import paired_comparison


def find_existing_reports() -> dict[tuple[str, str, int], dict]:
    found: dict[tuple[str, str, int], dict] = {}
    if not RUNS_DIR.exists():
        return found
    for path in sorted(RUNS_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        arm = data.get("arm")
        lang = data.get("lang")
        seed = data.get("seed")
        if (
            arm in ("blind", "reflective")
            and lang in ("en", "pt")
            and isinstance(seed, int)
            and data.get("selected_prompt") is not None
        ):
            data["report_path"] = str(path)
            found[(arm, lang, seed)] = data
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-seed EN/PT-BR evolution suite.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--langs", choices=["en", "pt"], nargs="+", default=["en", "pt"])
    parser.add_argument("--pop-size", type=int, default=8)
    parser.add_argument("--generations", type=int, default=6)
    parser.add_argument("--elitism", type=int, default=2)
    parser.add_argument("--minibatch-per-intent", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=750_000)
    parser.add_argument("--length-penalty", type=float, default=0.025)
    parser.add_argument("--top-k-val", type=int, default=2)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-suite-usd", type=float, default=30.0)
    args = parser.parse_args()

    settings = load_settings()
    existing = find_existing_reports()
    suite_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    shared_budget = BudgetTracker(
        ledger_path=settings.ledger_path,
        total_budget_usd=settings.total_budget_usd,
        run_budget_usd=args.max_suite_usd,
        run_id=f"suite_{suite_id}",
    )
    shared_client = VertexGeminiClient(settings=settings, budget=shared_budget)

    def run_lang_stream(lang: Language) -> dict[tuple[str, str, int], dict]:
        out: dict[tuple[str, str, int], dict] = {}
        arms: list[Arm] = ["blind", "reflective"]
        for seed in args.seeds:
            for arm in arms:
                key = (arm, lang, seed)
                if key in existing:
                    print(
                        f"[SKIP] {arm}/{lang}/s{seed} already completed "
                        f"({existing[key]['report_path']})",
                        flush=True,
                    )
                    out[key] = existing[key]
                    continue

                print(f"[START] {arm}/{lang}/s{seed}", flush=True)
                cfg = EvolutionConfig(
                    arm=arm,
                    lang=lang,
                    seed=seed,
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
                    budget=shared_budget,
                    client=shared_client,
                )
                out[key] = rep
                sel = rep.get("selected_prompt") or {}
                fb = rep["fair_budget"]
                ab = shared_budget.summary()
                print(
                    f"[DONE] {arm}/{lang}/s{seed}: val_acc={sel.get('val_accuracy', 0):.2%} "
                    f"val_f1={sel.get('val_macro_f1', 0):.4f} chars={sel.get('prompt_chars', 0)} "
                    f"| fair_tokens={fb['fair_total_tokens']} | "
                    f"project_usd=${ab['cumulative_project_usd']:.2f}/${settings.total_budget_usd:.2f}",
                    flush=True,
                )
        return out

    all_reports: dict[tuple[str, str, int], dict] = {}
    langs: list[Language] = list(dict.fromkeys(args.langs))
    with ThreadPoolExecutor(max_workers=len(langs)) as pool:
        futs = [pool.submit(run_lang_stream, lang) for lang in langs]
        for fut in as_completed(futs):
            all_reports.update(fut.result())

    print("\n================ SUITE SUMMARY (VALIDATION) ================")
    for lang in langs:
        print(f"\nLanguage: {lang.upper()}")
        blind_accs: list[float] = []
        refl_accs: list[float] = []
        for seed in args.seeds:
            rb = all_reports.get(("blind", lang, seed))
            rc = all_reports.get(("reflective", lang, seed))
            if not rb or not rc or not rb.get("selected_prompt") or not rc.get("selected_prompt"):
                print(f"  seed={seed}: INCOMPLETE")
                continue
            sb = rb["selected_prompt"]
            sc = rc["selected_prompt"]
            blind_accs.append(sb["val_accuracy"])
            refl_accs.append(sc["val_accuracy"])
            cmp = paired_comparison(
                rb["selected_validation_predictions"],
                rc["selected_validation_predictions"],
                seed=seed,
            )
            print(
                f"  seed={seed}: Blind={sb['val_accuracy']:.2%} (F1={sb['val_macro_f1']:.4f}, "
                f"{sb['prompt_chars']}c, {rb['fair_budget']['fair_total_tokens']}tok) | "
                f"Refl={sc['val_accuracy']:.2%} (F1={sc['val_macro_f1']:.4f}, "
                f"{sc['prompt_chars']}c, {rc['fair_budget']['fair_total_tokens']}tok) | "
                f"delta={cmp['delta_b_minus_a']:+.2%} (McNemar p={cmp['mcnemar_exact_p']:.4f})"
            )
        if blind_accs and refl_accs:
            mean_b = sum(blind_accs) / len(blind_accs)
            mean_c = sum(refl_accs) / len(refl_accs)
            print(
                f"  MEAN ({len(blind_accs)} seeds): Blind={mean_b:.2%} vs "
                f"Reflective={mean_c:.2%} (delta={mean_c - mean_b:+.2%})"
            )

    summary = shared_budget.summary()
    print(
        f"\nCumulative GCP spend: ${summary['cumulative_project_usd']:.4f} / "
        f"${settings.total_budget_usd:.2f} USD (remaining: ${summary['remaining_project_usd']:.4f})"
    )


if __name__ == "__main__":
    main()
