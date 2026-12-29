"""Run Arm A (hand-written baseline prompt) on validation.csv in EN and/or PT-BR.

Usage:
    uv run python scripts/run_baseline.py --lang both --split validation
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone

from prompt_evolution.budget import BudgetTracker
from prompt_evolution.client import VertexGeminiClient
from prompt_evolution.config import load_settings
from prompt_evolution.data import Language, Split
from prompt_evolution.evaluate import evaluate_prompt
from prompt_evolution.prompts import get_baseline_prompt


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate baseline prompt on Vertex AI Gemini.")
    parser.add_argument("--lang", choices=["en", "pt", "both"], default="both")
    parser.add_argument("--split", choices=["evolution", "validation", "test"], default="validation")
    parser.add_argument("--model", default=None, help="Override CLASSIFIER_MODEL from .env")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--thinking-level",
        choices=["MINIMAL", "LOW", "MEDIUM", "HIGH", "NONE"],
        default="LOW",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-usd", type=float, default=None, help="Per-run hard cap in USD")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only first N examples")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--allow-test", action="store_true", help="Explicit opt-in for test.csv")
    args = parser.parse_args()

    settings = load_settings()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_cap = args.max_usd if args.max_usd is not None else settings.run_budget_usd

    budget = BudgetTracker(
        ledger_path=settings.ledger_path,
        total_budget_usd=settings.total_budget_usd,
        run_budget_usd=run_cap,
        run_id=run_id,
    )
    client = VertexGeminiClient(settings=settings, budget=budget)

    langs: list[Language] = ["en", "pt"] if args.lang == "both" else [args.lang]
    split: Split = args.split
    thinking_level = None if args.thinking_level == "NONE" else args.thinking_level

    for lang in langs:
        prompt = get_baseline_prompt(lang)
        report = evaluate_prompt(
            prompt=prompt,
            lang=lang,
            split=split,
            settings=settings,
            budget=budget,
            client=client,
            model=args.model,
            temperature=args.temperature,
            thinking_level=thinking_level,
            max_workers=args.workers,
            use_cache=not args.no_cache,
            allow_test=args.allow_test,
            limit=args.limit,
            arm="baseline",
        )
        m = report["metrics"]
        b = report["budget"]
        print(f"\n=== Baseline ({lang.upper()}) on {split} [{report['model']}] ===")
        print(f"Model versions : {', '.join(report['model_versions_observed'])}")
        print(f"Accuracy       : {m['accuracy']:.2%} ({m['correct']}/{m['n']})  95% CI {m['accuracy_ci95']}")
        print(f"Macro F1       : {m['macro_f1']:.4f}")
        print(f"Prompt size    : {report['prompt_chars']} chars / {report['prompt_words']} words")
        print(f"Cache hits     : {report['cache_hits']}/{m['n']}")
        print(
            f"Tokens (run)   : in={b['input_tokens']} (cached={b['cached_input_tokens']}), "
            f"out={b['output_tokens']}, thoughts={b['thought_tokens']}, total={b['total_tokens']}"
        )
        print(
            f"Cost (est USD) : run=${b['run_usd']:.4f} | "
            f"project=${b['cumulative_project_usd']:.4f} / ${settings.total_budget_usd:.2f}"
        )
        print("Top confusions :")
        for c in m["top_confusions"][:5]:
            print(f"  - {c['true']} -> {c['pred']} ({c['count']})")
        if "report_path" in report:
            print(f"Report saved   : {report['report_path']}")


if __name__ == "__main__":
    main()
