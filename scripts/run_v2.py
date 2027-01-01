"""Phase 2 pre-registered experiments runner (Experiments 2.1 through 2.5) with per-prompt resume.

Sub-experiments:
  - variance     : 2.1 Decompose Arm D variance (rewrite stochasticity vs error selection) + Best-of-K
  - self-reflect : 2.2 Classifier (gemini-3.8-flash) reflecting on itself vs gemini-helium
  - model-swap   : 2.3 Cross-model portability (run Flash Arm D prompts on an alternate classifier)
  - dirty-labels : 2.4 Reflecting on unreviewed data/draft/evolution.csv vs cleaned data/evolution.csv
  - abstention   : 2.5 Production abstention, top-2 recall, and expected routing cost

Persists progress after EVERY prompt to runs/v2_state.json so restarts resume with zero lost work.
"""

from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

from prompt_evolution.budget import BudgetTracker
from prompt_evolution.client import VertexGeminiClient
from prompt_evolution.config import CACHE_DIR, DATA_DIR, REPO_ROOT, RUNS_DIR, load_settings
from prompt_evolution.data import Language, intent_labels, load_split
from prompt_evolution.evaluate import EvalCache, evaluate_prompt
from prompt_evolution.evolution import build_stratified_folds
from prompt_evolution.metrics import compute_abstention_metrics, paired_comparison
from prompt_evolution.operators import mutate_reflective
from prompt_evolution.prompts import PromptIndividual, get_baseline_prompt

EST_USD_PER_CALL = 0.00125
EST_USD_PER_CAL_CALL = 0.00145
EST_USD_PER_REFLECT = 0.006
STATE_PATH = RUNS_DIR / "v2_state.json"


def load_public_summary() -> dict:
    return json.loads((REPO_ROOT / "results" / "summary.json").read_text(encoding="utf-8"))


def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {}


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(STATE_PATH)


def simulate_best_of_k(
    candidates: list[dict],
    ks: tuple[int, ...] = (1, 3, 5),
    trials: int = 2000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    rng = random.Random(seed)
    out: dict[str, dict[str, float]] = {}
    for k in ks:
        if k > len(candidates):
            continue
        test_accs: list[float] = []
        val_accs: list[float] = []
        for _ in range(trials):
            sample = rng.sample(candidates, k=k)
            winner = max(sample, key=lambda c: (c["val_acc"], -c["prompt_chars"]))
            val_accs.append(winner["val_acc"])
            test_accs.append(winner["test_acc"])
        mean_t = sum(test_accs) / len(test_accs)
        std_t = (sum((x - mean_t) ** 2 for x in test_accs) / len(test_accs)) ** 0.5
        out[f"k={k}"] = {
            "mean_val_acc": round(sum(val_accs) / len(val_accs), 4),
            "mean_test_acc": round(mean_t, 4),
            "std_test_acc": round(std_t, 4),
        }
    return out


def evaluate_calibrated_prompt(
    *,
    prompt: PromptIndividual,
    lang: Language,
    split: str,
    settings,
    budget: BudgetTracker,
    client: VertexGeminiClient,
    workers: int,
    allow_test: bool,
) -> dict:
    examples = load_split(split, allow_test=allow_test)  # type: ignore[arg-type]
    labels = intent_labels(lang)
    rendered = prompt.render(labels)
    p_hash = prompt.content_hash()
    model = settings.classifier_model
    cache = EvalCache(CACHE_DIR / "eval_cache_cal.jsonl")

    def eval_one(ex) -> dict:
        key = f"cal|{model}|t=0.0|tl=LOW|{p_hash}|{lang}|{ex.source_row}"
        cached = cache.get(key)
        if cached is not None:
            return {
                "source_row": ex.source_row,
                "true": ex.label(lang),
                "pred": cached["intent"],
                "runner_up": cached["runner_up"],
                "confidence": cached["confidence"],
                "should_escalate": cached["should_escalate"],
                "correct": ex.label(lang) == cached["intent"],
            }
        res = client.classify_calibrated(
            system_instruction=rendered,
            message_text=ex.text(lang),
            labels=labels,
            model=model,
        )
        cache.put(
            key,
            {
                "intent": res.intent,
                "runner_up": res.runner_up,
                "confidence": res.confidence,
                "should_escalate": res.should_escalate,
                "model_version": res.model_version,
                "input_tokens": res.usage.input_tokens,
                "cached_input_tokens": res.usage.cached_input_tokens,
                "output_tokens": res.usage.output_tokens,
                "thought_tokens": res.usage.thought_tokens,
                "estimated_usd": res.estimated_usd,
            },
        )
        return {
            "source_row": ex.source_row,
            "true": ex.label(lang),
            "pred": res.intent,
            "runner_up": res.runner_up,
            "confidence": res.confidence,
            "should_escalate": res.should_escalate,
            "correct": ex.label(lang) == res.intent,
        }

    by_row: dict[int, dict] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(eval_one, ex) for ex in examples]
        for fut in as_completed(futs):
            rec = fut.result()
            by_row[rec["source_row"]] = rec

    ordered = [by_row[ex.source_row] for ex in examples]
    return {
        "prompt_hash": p_hash,
        "prompt_chars": len(rendered),
        "abstention_metrics": compute_abstention_metrics(ordered),
        "predictions": ordered,
    }


def estimate_plan(
    exps: list[str],
    *,
    variance_n: int,
    langs: list[str],
    seeds: list[int],
    include_test: bool,
) -> dict[str, dict[str, float | int]]:
    rows_per_prompt = 120 + (479 if include_test else 0)
    plan: dict[str, dict[str, float | int]] = {}
    if "variance" in exps:
        n_prompts = 2 * variance_n + 1
        cls_calls = n_prompts * rows_per_prompt
        usd = cls_calls * EST_USD_PER_CALL + n_prompts * EST_USD_PER_REFLECT
        plan["2.1_variance"] = {"prompts": n_prompts, "cls_calls": cls_calls, "est_usd": round(usd, 2)}
    if "self-reflect" in exps:
        n_prompts = len(langs) * len(seeds)
        cls_calls = n_prompts * rows_per_prompt
        usd = cls_calls * EST_USD_PER_CALL + n_prompts * EST_USD_PER_REFLECT
        plan["2.2_self_reflect"] = {"prompts": n_prompts, "cls_calls": cls_calls, "est_usd": round(usd, 2)}
    if "model-swap" in exps:
        n_prompts = len(langs) * (1 + len(seeds))
        cls_calls = n_prompts * (479 if include_test else 120)
        usd = cls_calls * EST_USD_PER_CALL
        plan["2.3_model_swap"] = {"prompts": n_prompts, "cls_calls": cls_calls, "est_usd": round(usd, 2)}
    if "dirty-labels" in exps:
        n_prompts = len(langs) * len(seeds)
        cls_calls = len(langs) * 120 + n_prompts * rows_per_prompt
        usd = cls_calls * EST_USD_PER_CALL + n_prompts * EST_USD_PER_REFLECT
        plan["2.4_dirty_labels"] = {"prompts": n_prompts, "cls_calls": cls_calls, "est_usd": round(usd, 2)}
    if "abstention" in exps:
        n_prompts = len(langs) * (1 + len(seeds))
        cls_calls = n_prompts * rows_per_prompt
        usd = cls_calls * EST_USD_PER_CAL_CALL
        plan["2.5_abstention"] = {"prompts": n_prompts, "cls_calls": cls_calls, "est_usd": round(usd, 2)}
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 pre-registered experiments (resumable).")
    parser.add_argument(
        "--exp",
        choices=["variance", "self-reflect", "model-swap", "dirty-labels", "abstention", "all"],
        default="all",
    )
    parser.add_argument("--langs", choices=["en", "pt"], nargs="+", default=["en", "pt"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--variance-n", type=int, default=10, help="Runs per factor in Exp 2.1")
    parser.add_argument("--alt-model", default="gemini-helium", help="Alternate classifier for Exp 2.3")
    parser.add_argument(
        "--alt-thinking-level",
        choices=["MINIMAL", "LOW", "MEDIUM", "HIGH", "NONE"],
        default="MINIMAL",
    )
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--max-usd", type=float, default=35.0)
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    exps = (
        ["variance", "self-reflect", "model-swap", "dirty-labels", "abstention"]
        if args.exp == "all"
        else [args.exp]
    )

    plan = estimate_plan(
        exps,
        variance_n=args.variance_n,
        langs=args.langs,
        seeds=args.seeds,
        include_test=args.allow_test or args.dry_run,
    )
    total_calls = sum(int(v["cls_calls"]) for v in plan.values())
    total_usd = round(sum(float(v["est_usd"]) for v in plan.values()), 2)
    print("=== Phase 2 Execution Cost Estimate (upper bound, pre-cache) ===")
    for name, info in plan.items():
        print(
            f"  {name:18s}: prompts={info['prompts']:>2} | "
            f"cls_calls={info['cls_calls']:>5} | est_usd=${info['est_usd']:.2f}"
        )
    print(f"  TOTAL             : cls_calls={total_calls:>5} | est_usd=${total_usd:.2f}")

    if args.dry_run:
        return

    settings = load_settings()
    summary = load_public_summary()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    budget = BudgetTracker(
        ledger_path=settings.ledger_path,
        total_budget_usd=settings.total_budget_usd,
        run_budget_usd=args.max_usd,
        run_id=f"v2_{run_id}",
    )
    client = VertexGeminiClient(settings=settings, budget=budget)
    state = load_state()

    # --- 2.1 Variance Decomposition (EN) ---
    if "variance" in exps:
        print("\n=== Exp 2.1: Variance Decomposition (EN) ===", flush=True)
        lang: Language = "en"
        labels = intent_labels(lang)
        baseline = get_baseline_prompt(lang)
        evo_rows = load_split("evolution")
        evo_by_id = {e.source_row: e for e in evo_rows}
        base_evo = evaluate_prompt(
            prompt=baseline,
            lang=lang,
            split="evolution",
            settings=settings,
            budget=budget,
            client=client,
            max_workers=args.workers,
            use_cache=True,
            save_report=False,
            arm="v2_var_base_evo",
        )
        all_errors = [
            {
                "source_row": p["source_row"],
                "text": evo_by_id[p["source_row"]].text(lang),
                "true": p["true"],
                "pred": p["pred"],
            }
            for p in base_evo["predictions"]
            if not p["correct"]
        ]
        fold0_ids = {e.source_row for e in build_stratified_folds(evo_rows, lang, 42, 5)[0]}
        fold0_errors = [e for e in all_errors if e["source_row"] in fold0_ids]
        fixed_8 = random.Random(42).sample(fold0_errors, k=min(8, len(fold0_errors)))

        v_state = state.setdefault("exp_2_1_variance", {})
        fa_map: dict[str, dict] = v_state.setdefault("factor_a_by_tag", {})
        fb_map: dict[str, dict] = v_state.setdefault("factor_b_by_tag", {})
        v_state["n_total_evo_errors"] = len(all_errors)

        def score_candidate(tag: str, op) -> dict:
            v = evaluate_prompt(
                prompt=op.prompt,
                lang=lang,
                split="validation",
                settings=settings,
                budget=budget,
                client=client,
                max_workers=args.workers,
                use_cache=True,
                save_report=False,
                arm=f"v2_var_{tag}_val",
            )
            entry = {
                "tag": tag,
                "prompt_hash": op.prompt.content_hash(),
                "prompt_chars": v["prompt_chars"],
                "val_acc": v["metrics"]["accuracy"],
                "val_f1": v["metrics"]["macro_f1"],
                "diagnosis": op.diagnosis,
                "prompt_blocks": op.prompt.to_dict(),
            }
            if args.allow_test:
                t = evaluate_prompt(
                    prompt=op.prompt,
                    lang=lang,
                    split="test",
                    settings=settings,
                    budget=budget,
                    client=client,
                    max_workers=args.workers,
                    use_cache=True,
                    allow_test=True,
                    save_report=False,
                    arm=f"v2_var_{tag}_test",
                )
                entry["test_acc"] = t["metrics"]["accuracy"]
                entry["test_f1"] = t["metrics"]["macro_f1"]
                entry["test_predictions"] = t["predictions"]
            print(
                f"  [{tag}] val={entry['val_acc']:.2%}"
                + (f" | test={entry['test_acc']:.2%}" if "test_acc" in entry else "")
                + f" ({entry['prompt_chars']}c)",
                flush=True,
            )
            return entry

        if "fixed8_t0" in fa_map:
            print(
                f"  [SKIP fixed8_t0] val={fa_map['fixed8_t0']['val_acc']:.2%} "
                f"| test={fa_map['fixed8_t0'].get('test_acc', 0):.2%}",
                flush=True,
            )
        else:
            op_det = mutate_reflective(
                client=client, parent=baseline, errors=fixed_8, lang=lang, labels=labels, temperature=0.0
            )
            fa_map["fixed8_t0"] = score_candidate("fixed8_t0", op_det)
            save_state(state)

        for i in range(args.variance_n):
            tag = f"fixed8_t05_r{i}"
            if tag in fa_map:
                print(
                    f"  [SKIP {tag}] val={fa_map[tag]['val_acc']:.2%} "
                    f"| test={fa_map[tag].get('test_acc', 0):.2%}",
                    flush=True,
                )
                continue
            op = mutate_reflective(
                client=client, parent=baseline, errors=fixed_8, lang=lang, labels=labels, temperature=0.5
            )
            fa_map[tag] = score_candidate(tag, op)
            save_state(state)

        for i in range(args.variance_n):
            tag = f"resamp8_t0_r{i}"
            if tag in fb_map:
                print(
                    f"  [SKIP {tag}] val={fb_map[tag]['val_acc']:.2%} "
                    f"| test={fb_map[tag].get('test_acc', 0):.2%}",
                    flush=True,
                )
                continue
            subset = random.Random(100 + i).sample(all_errors, k=min(8, len(all_errors)))
            op = mutate_reflective(
                client=client, parent=baseline, errors=subset, lang=lang, labels=labels, temperature=0.0
            )
            fb_map[tag] = score_candidate(tag, op)
            save_state(state)

        fa_list = [fa_map[f"fixed8_t05_r{i}"] for i in range(args.variance_n)]
        fb_list = [fb_map[f"resamp8_t0_r{i}"] for i in range(args.variance_n)]
        if args.allow_test:
            v_state["best_of_k_factor_a"] = simulate_best_of_k(fa_list)
            v_state["best_of_k_factor_b"] = simulate_best_of_k(fb_list)
            v_state["best_of_k_combined"] = simulate_best_of_k(fa_list + fb_list)
        save_state(state)
        b_now = budget.summary()
        print(
            f"  [DONE 2.1_variance] project=${b_now['cumulative_project_usd']:.2f}/${settings.total_budget_usd:.2f}",
            flush=True,
        )

    # --- 2.2 Self-Reflection (Flash reflecting on itself) ---
    if "self-reflect" in exps:
        print("\n=== Exp 2.2: Self-Reflection (gemini-3.8-flash optimizer) ===", flush=True)
        sr_out: dict = state.setdefault("exp_2_2_self_reflect", {})
        for lang_s in args.langs:
            lang = lang_s  # type: ignore[assignment]
            labels = intent_labels(lang)
            baseline = get_baseline_prompt(lang)
            evo_rows = load_split("evolution")
            evo_by_id = {e.source_row: e for e in evo_rows}
            sr_lang = sr_out.setdefault(lang, {})
            if all(str(s) in sr_lang for s in args.seeds):
                print(f"  [SKIP SelfRefl {lang.upper()}] all seeds already done", flush=True)
                continue
            base_evo = evaluate_prompt(
                prompt=baseline,
                lang=lang,
                split="evolution",
                settings=settings,
                budget=budget,
                client=client,
                max_workers=args.workers,
                use_cache=True,
                save_report=False,
                arm="v2_sr_base_evo",
            )
            for seed in args.seeds:
                if str(seed) in sr_lang:
                    print(f"  [SKIP SelfRefl {lang.upper()} s{seed}] already done", flush=True)
                    continue
                fold0_ids = {e.source_row for e in build_stratified_folds(evo_rows, lang, seed, 5)[0]}
                errs = [
                    {
                        "source_row": p["source_row"],
                        "text": evo_by_id[p["source_row"]].text(lang),
                        "true": p["true"],
                        "pred": p["pred"],
                    }
                    for p in base_evo["predictions"]
                    if p["source_row"] in fold0_ids and not p["correct"]
                ]
                err_sample = random.Random(seed).sample(errs, k=min(8, len(errs)))
                op = mutate_reflective(
                    client=client,
                    parent=baseline,
                    errors=err_sample,
                    lang=lang,
                    labels=labels,
                    model=settings.classifier_model,
                    temperature=0.5,
                )
                v = evaluate_prompt(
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
                    arm=f"v2_sr_val_s{seed}",
                )
                rec = {
                    "prompt_chars": v["prompt_chars"],
                    "val_metrics": v["metrics"],
                    "diagnosis": op.diagnosis,
                    "prompt_blocks": op.prompt.to_dict(),
                }
                if args.allow_test:
                    t = evaluate_prompt(
                        prompt=op.prompt,
                        lang=lang,
                        split="test",
                        settings=settings,
                        budget=budget,
                        client=client,
                        max_workers=args.workers,
                        use_cache=True,
                        allow_test=True,
                        seed=seed,
                        save_report=False,
                        arm=f"v2_sr_test_s{seed}",
                    )
                    rec["test_metrics"] = t["metrics"]
                    rec["test_predictions"] = t["predictions"]
                sr_lang[str(seed)] = rec
                save_state(state)
                print(
                    f"  [SelfRefl {lang.upper()} s{seed}] val={v['metrics']['accuracy']:.2%}"
                    + (f" | test={rec['test_metrics']['accuracy']:.2%}" if "test_metrics" in rec else "")
                    + f" ({v['prompt_chars']}c)",
                    flush=True,
                )
        b_now = budget.summary()
        print(
            f"  [DONE 2.2_self_reflect] project=${b_now['cumulative_project_usd']:.2f}/${settings.total_budget_usd:.2f}",
            flush=True,
        )

    # --- 2.3 Cross-Model Portability ---
    if "model-swap" in exps:
        print(f"\n=== Exp 2.3: Cross-Model Portability (classifier={args.alt_model}) ===", flush=True)
        alt_tl = None if args.alt_thinking_level == "NONE" else args.alt_thinking_level
        split_name = "test" if args.allow_test else "validation"
        ms_out: dict = state.setdefault(
            "exp_2_3_model_swap",
            {"alt_model": args.alt_model, "alt_thinking_level": alt_tl, "split": split_name},
        )
        for lang_s in args.langs:
            lang = lang_s  # type: ignore[assignment]
            ms_lang = ms_out.setdefault(lang, {"arm_d": {}})
            if "baseline_predictions" in ms_lang:
                base_preds_list = ms_lang["baseline_predictions"]
                print(
                    f"  [SKIP {args.alt_model} {lang.upper()} BASE] "
                    f"{split_name}={ms_lang['baseline']['accuracy']:.2%}",
                    flush=True,
                )
            else:
                base_rep = evaluate_prompt(
                    prompt=get_baseline_prompt(lang),
                    lang=lang,
                    split=split_name,  # type: ignore[arg-type]
                    settings=settings,
                    budget=budget,
                    client=client,
                    model=args.alt_model,
                    thinking_level=alt_tl,
                    max_workers=args.workers,
                    use_cache=True,
                    allow_test=args.allow_test,
                    save_report=False,
                    arm="v2_ms_base",
                )
                ms_lang["baseline"] = base_rep["metrics"]
                ms_lang["baseline_predictions"] = base_rep["predictions"]
                base_preds_list = base_rep["predictions"]
                save_state(state)
                print(
                    f"  [{args.alt_model} {lang.upper()} BASE] {split_name}={base_rep['metrics']['accuracy']:.2%}",
                    flush=True,
                )
            for seed in args.seeds:
                if str(seed) in ms_lang["arm_d"]:
                    print(f"  [SKIP {args.alt_model} {lang.upper()} D s{seed}] already done", flush=True)
                    continue
                blocks = summary["arm_d_one_shot"][lang]["seeds"][str(seed)]["prompt_blocks"]
                d_rep = evaluate_prompt(
                    prompt=PromptIndividual(**blocks),
                    lang=lang,
                    split=split_name,  # type: ignore[arg-type]
                    settings=settings,
                    budget=budget,
                    client=client,
                    model=args.alt_model,
                    thinking_level=alt_tl,
                    max_workers=args.workers,
                    use_cache=True,
                    allow_test=args.allow_test,
                    seed=seed,
                    save_report=False,
                    arm=f"v2_ms_d_s{seed}",
                )
                cmp = paired_comparison(base_preds_list, d_rep["predictions"], seed=seed)
                ms_lang["arm_d"][str(seed)] = {
                    "metrics": d_rep["metrics"],
                    "vs_baseline": cmp,
                    "predictions": d_rep["predictions"],
                }
                save_state(state)
                print(
                    f"  [{args.alt_model} {lang.upper()} D s{seed}] {split_name}={d_rep['metrics']['accuracy']:.2%} "
                    f"(delta={cmp['delta_b_minus_a']:+.2%}, p={cmp['mcnemar_exact_p']:.4f})",
                    flush=True,
                )
        b_now = budget.summary()
        print(
            f"  [DONE 2.3_model_swap] project=${b_now['cumulative_project_usd']:.2f}/${settings.total_budget_usd:.2f}",
            flush=True,
        )

    # --- 2.4 Dirty vs Clean Labels ---
    if "dirty-labels" in exps:
        print("\n=== Exp 2.4: Reflection on Unreviewed (Draft) Labels ===", flush=True)
        draft_dir = DATA_DIR / "draft"
        dl_out: dict = state.setdefault("exp_2_4_dirty_labels", {})
        for lang_s in args.langs:
            lang = lang_s  # type: ignore[assignment]
            dl_lang = dl_out.setdefault(lang, {})
            if all(str(s) in dl_lang for s in args.seeds):
                print(f"  [SKIP DirtyD {lang.upper()}] all seeds already done", flush=True)
                continue
            labels = intent_labels(lang)
            baseline = get_baseline_prompt(lang)
            draft_evo = load_split("evolution", data_dir=draft_dir)
            draft_by_id = {e.source_row: e for e in draft_evo}
            cache = EvalCache(settings.eval_cache_path)
            rendered_base = baseline.render(labels)
            base_hash = baseline.content_hash()

            def eval_draft_row(
                ex,
                *,
                _base_hash: str = base_hash,
                _lang: Language = lang,
                _cache: EvalCache = cache,
                _rendered_base: str = rendered_base,
                _labels: list[str] = labels,
            ) -> tuple[int, str]:
                key = f"{settings.classifier_model}|t=0.0|tl=LOW|{_base_hash}|{_lang}|{ex.source_row}"
                cached = _cache.get(key)
                if cached is not None:
                    return ex.source_row, cached["intent"]
                res = client.classify(
                    system_instruction=_rendered_base,
                    message_text=ex.text(_lang),
                    labels=_labels,
                )
                _cache.put(
                    key,
                    {
                        "intent": res.intent,
                        "model_version": res.model_version,
                        "input_tokens": res.usage.input_tokens,
                        "cached_input_tokens": res.usage.cached_input_tokens,
                        "output_tokens": res.usage.output_tokens,
                        "thought_tokens": res.usage.thought_tokens,
                        "estimated_usd": res.estimated_usd,
                    },
                )
                return ex.source_row, res.intent

            base_preds: dict[int, str] = {}
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for rid, pred_lbl in pool.map(eval_draft_row, draft_evo):
                    base_preds[rid] = pred_lbl

            for seed in args.seeds:
                if str(seed) in dl_lang:
                    print(f"  [SKIP DirtyD {lang.upper()} s{seed}] already done", flush=True)
                    continue
                fold0_ids = {e.source_row for e in build_stratified_folds(draft_evo, lang, seed, 5)[0]}
                errs = [
                    {
                        "source_row": rid,
                        "text": draft_by_id[rid].text(lang),
                        "true": draft_by_id[rid].label(lang),
                        "pred": base_preds[rid],
                    }
                    for rid in sorted(fold0_ids)
                    if base_preds[rid] != draft_by_id[rid].label(lang)
                ]
                err_sample = random.Random(seed).sample(errs, k=min(8, len(errs)))
                op = mutate_reflective(
                    client=client,
                    parent=baseline,
                    errors=err_sample,
                    lang=lang,
                    labels=labels,
                    temperature=0.5,
                )
                v = evaluate_prompt(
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
                    arm=f"v2_dirty_val_s{seed}",
                )
                rec = {
                    "n_draft_fold0_errors": len(errs),
                    "prompt_chars": v["prompt_chars"],
                    "val_metrics": v["metrics"],
                    "diagnosis": op.diagnosis,
                    "prompt_blocks": op.prompt.to_dict(),
                }
                if args.allow_test:
                    t = evaluate_prompt(
                        prompt=op.prompt,
                        lang=lang,
                        split="test",
                        settings=settings,
                        budget=budget,
                        client=client,
                        max_workers=args.workers,
                        use_cache=True,
                        allow_test=True,
                        seed=seed,
                        save_report=False,
                        arm=f"v2_dirty_test_s{seed}",
                    )
                    rec["test_metrics"] = t["metrics"]
                    rec["test_predictions"] = t["predictions"]
                dl_lang[str(seed)] = rec
                save_state(state)
                print(
                    f"  [DirtyD {lang.upper()} s{seed}] val={v['metrics']['accuracy']:.2%}"
                    + (f" | test={rec['test_metrics']['accuracy']:.2%}" if "test_metrics" in rec else "")
                    + f" (draft_errs={len(errs)}, {v['prompt_chars']}c)",
                    flush=True,
                )
        b_now = budget.summary()
        print(
            f"  [DONE 2.4_dirty_labels] project=${b_now['cumulative_project_usd']:.2f}/${settings.total_budget_usd:.2f}",
            flush=True,
        )

    # --- 2.5 Abstention & Calibration ---
    if "abstention" in exps:
        print("\n=== Exp 2.5: Abstention & Calibration ===", flush=True)
        split_name = "test" if args.allow_test else "validation"
        ab_out: dict = state.setdefault("exp_2_5_abstention", {"split": split_name})
        for lang_s in args.langs:
            lang = lang_s  # type: ignore[assignment]
            ab_lang = ab_out.setdefault(lang, {"arm_d": {}})
            if "baseline" in ab_lang:
                print(f"  [SKIP Cal {lang.upper()} BASE] already done", flush=True)
            else:
                base_cal = evaluate_calibrated_prompt(
                    prompt=get_baseline_prompt(lang),
                    lang=lang,
                    split=split_name,
                    settings=settings,
                    budget=budget,
                    client=client,
                    workers=args.workers,
                    allow_test=args.allow_test,
                )
                ab_lang["baseline"] = base_cal["abstention_metrics"]
                ab_lang["baseline_predictions"] = base_cal["predictions"]
                save_state(state)
                bm = base_cal["abstention_metrics"]
                print(
                    f"  [Cal {lang.upper()} BASE] top1={bm['forced_top1_accuracy']:.2%} "
                    f"top2={bm['top2_recall']:.2%} | high_conf cov={bm['policy_high_conf_only']['coverage']:.2%} "
                    f"sel_acc={bm['policy_high_conf_only']['selective_accuracy']:.2%}",
                    flush=True,
                )
            for seed in args.seeds:
                if str(seed) in ab_lang["arm_d"]:
                    print(f"  [SKIP Cal {lang.upper()} D s{seed}] already done", flush=True)
                    continue
                blocks = summary["arm_d_one_shot"][lang]["seeds"][str(seed)]["prompt_blocks"]
                d_cal = evaluate_calibrated_prompt(
                    prompt=PromptIndividual(**blocks),
                    lang=lang,
                    split=split_name,
                    settings=settings,
                    budget=budget,
                    client=client,
                    workers=args.workers,
                    allow_test=args.allow_test,
                )
                dm = d_cal["abstention_metrics"]
                ab_lang["arm_d"][str(seed)] = {
                    "abstention_metrics": dm,
                    "predictions": d_cal["predictions"],
                }
                save_state(state)
                print(
                    f"  [Cal {lang.upper()} D s{seed}] top1={dm['forced_top1_accuracy']:.2%} "
                    f"top2={dm['top2_recall']:.2%} | high_conf cov={dm['policy_high_conf_only']['coverage']:.2%} "
                    f"sel_acc={dm['policy_high_conf_only']['selective_accuracy']:.2%}",
                    flush=True,
                )
        b_now = budget.summary()
        print(
            f"  [DONE 2.5_abstention] project=${b_now['cumulative_project_usd']:.2f}/${settings.total_budget_usd:.2f}",
            flush=True,
        )

    state["last_run_id"] = run_id
    state["last_updated_utc"] = datetime.now(timezone.utc).isoformat()
    state["budget"] = budget.summary()
    save_state(state)
    b = budget.summary()
    print(
        f"\nPhase 2 ({args.exp}) complete! Run cost=${b['run_usd']:.4f} | "
        f"Project total=${b['cumulative_project_usd']:.4f} / ${settings.total_budget_usd:.2f}"
    )
    print(f"Saved: {STATE_PATH}")


if __name__ == "__main__":
    main()
