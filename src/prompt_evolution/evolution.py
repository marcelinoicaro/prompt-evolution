"""Genetic evolution engine for Arm B (blind EvoPrompt) and Arm C (reflective GEPA).

Key protocol guarantees:
- Fitness and reflection read ONLY evolution.csv (never validation.csv or test.csv).
- Both arms start from the exact same initial population per (lang, seed).
- Equal-cost accounting tracks fair experiment tokens (including classifier + optimizer
  tokens, charging shared initial population identically to both arms) while disk cache
  prevents paying twice on GCP for repeated evaluations.
- Validation checkpoints are recorded purely for plotting/final model selection and are
  never fed back into fitness, parent selection, or reflection.
"""

from __future__ import annotations

import collections
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from prompt_evolution.budget import BudgetExceededError, BudgetTracker
from prompt_evolution.client import VertexGeminiClient
from prompt_evolution.config import CACHE_DIR, RUNS_DIR, Settings
from prompt_evolution.data import Example, Language, intent_labels, load_split
from prompt_evolution.evaluate import EvalCache, evaluate_prompt
from prompt_evolution.operators import (
    crossover_and_mutate_blind,
    generate_initial_variant,
    mutate_reflective,
)
from prompt_evolution.prompts import PromptIndividual, get_baseline_prompt

Arm = Literal["blind", "reflective"]


@dataclass
class EvolutionConfig:
    arm: Arm
    lang: Language
    seed: int = 42
    population_size: int = 8
    max_generations: int = 6
    elitism: int = 2
    tournament_size: int = 3
    minibatch_per_intent: int = 5  # 5 * 12 = 60 examples (Option 1)
    max_fair_tokens: int = 750_000  # equal-cost token budget for B and C
    length_penalty: float = 0.025  # penalty per 1,000 prompt chars (0.0 for ablation)
    reflection_error_sample: int = 8
    classifier_model: str | None = None
    optimizer_model: str | None = None
    classifier_temperature: float = 0.0
    classifier_thinking_level: str | None = "LOW"
    workers: int = 24
    eval_val_checkpoints: bool = True
    top_k_final_validation: int = 2
    concise_hint: bool = True


@dataclass
class EvaluatedCandidate:
    prompt: PromptIndividual
    prompt_hash: str
    origin: str
    generation_created: int
    prompt_chars: int
    prompt_words: int
    accuracy: float
    fitness: float
    correct: int
    n_eval: int
    errors: list[dict] = field(default_factory=list)
    diagnosis: str = ""
    fold_idx: int = 0


def build_stratified_folds(
    examples: list[Example],
    lang: Language,
    seed: int,
    per_intent: int = 5,
) -> list[list[Example]]:
    """Split evolution.csv into 2 stratified folds (e.g. 60 + 60 examples, 5 per intent)."""
    by_label: dict[str, list[Example]] = collections.defaultdict(list)
    for ex in examples:
        by_label[ex.label(lang)].append(ex)

    rng = random.Random(seed)
    fold0: list[Example] = []
    fold1: list[Example] = []
    for label in sorted(by_label):
        items = list(by_label[label])
        rng.shuffle(items)
        fold0.extend(items[:per_intent])
        fold1.extend(items[per_intent : 2 * per_intent])
    return [fold0, fold1]


def compute_fitness(accuracy: float, prompt_chars: int, length_penalty: float) -> float:
    return accuracy - length_penalty * (prompt_chars / 1000.0)


def _init_pop_cache_path(lang: Language, seed: int, pop_size: int, optimizer_model: str) -> Path:
    safe_model = optimizer_model.replace("/", "_")
    return CACHE_DIR / f"init_pop_{lang}_seed{seed}_p{pop_size}_{safe_model}.json"


def load_or_create_initial_population(
    *,
    client: VertexGeminiClient,
    settings: Settings,
    lang: Language,
    labels: list[str],
    seed: int,
    pop_size: int,
    optimizer_model: str,
) -> tuple[list[PromptIndividual], int, float]:
    """Return shared initial population and its exact token/USD generation cost."""
    cache_path = _init_pop_cache_path(lang, seed, pop_size, optimizer_model)
    if cache_path.exists():
        saved = json.loads(cache_path.read_text(encoding="utf-8"))
        prompts = [PromptIndividual(**p) for p in saved["prompts"]]
        return prompts, int(saved["gen_tokens"]), float(saved["gen_usd"])

    baseline = get_baseline_prompt(lang)
    prompts = [baseline]
    gen_tokens = 0
    gen_usd = 0.0
    for idx in range(1, pop_size):
        op = generate_initial_variant(
            client=client,
            baseline=baseline,
            lang=lang,
            labels=labels,
            variant_index=idx,
            model=optimizer_model,
        )
        prompts.append(op.prompt)
        gen_tokens += op.usage.total_tokens
        gen_usd += op.estimated_usd

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(
            {
                "lang": lang,
                "seed": seed,
                "pop_size": pop_size,
                "optimizer_model": optimizer_model,
                "gen_tokens": gen_tokens,
                "gen_usd": round(gen_usd, 6),
                "prompts": [p.to_dict() for p in prompts],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return prompts, gen_tokens, gen_usd


def run_evolution(
    *,
    config: EvolutionConfig,
    settings: Settings,
    budget: BudgetTracker,
    client: VertexGeminiClient,
    save_report: bool = True,
) -> dict:
    """Execute Arm B (blind) or Arm C (reflective) under an equal fair-token budget."""
    rng = random.Random(config.seed)
    labels = intent_labels(config.lang)
    evo_examples = load_split("evolution")
    folds = build_stratified_folds(
        evo_examples, config.lang, config.seed, per_intent=config.minibatch_per_intent
    )

    classifier_model = config.classifier_model or settings.classifier_model
    optimizer_model = config.optimizer_model or settings.optimizer_model

    disk_cache = EvalCache(settings.eval_cache_path)
    # In-run cache tracks evaluations already paid for INSIDE this run (so Arm B and C
    # each pay fair experiment tokens for the shared initial population and unique offspring).
    run_eval_seen: set[str] = set()
    fair_classifier_tokens = 0
    fair_optimizer_tokens = 0
    fair_usd = 0.0

    def fair_total_tokens() -> int:
        return fair_classifier_tokens + fair_optimizer_tokens

    def evaluate_batch_on_fold(
        items: list[tuple[PromptIndividual, str, int, str]],
        fold_idx: int,
    ) -> list[EvaluatedCandidate]:
        """Evaluate multiple candidates across a fold in one shared thread pool."""
        nonlocal fair_classifier_tokens, fair_usd
        fold = folds[fold_idx]
        prepared = []
        tasks: list[tuple[int, Example, str, str]] = []
        for idx, (prompt, origin, gen_created, diagnosis) in enumerate(items):
            rendered = prompt.render(labels)
            p_hash = prompt.content_hash()
            prepared.append(
                (prompt, origin, gen_created, diagnosis, rendered, p_hash, len(rendered), len(rendered.split()))
            )
            for ex in fold:
                tasks.append((idx, ex, rendered, p_hash))

        def eval_one(
            cand_idx: int, ex: Example, rendered: str, p_hash: str
        ) -> tuple[int, Example, str, int, float, str]:
            key = (
                f"{classifier_model}|t={config.classifier_temperature}|"
                f"tl={config.classifier_thinking_level}|{p_hash}|{config.lang}|{ex.source_row}"
            )
            cached = disk_cache.get(key)
            if cached is not None:
                tokens = (
                    int(cached["input_tokens"])
                    + int(cached["output_tokens"])
                    + int(cached["thought_tokens"])
                )
                return cand_idx, ex, cached["intent"], tokens, float(cached["estimated_usd"]), key

            res = client.classify(
                system_instruction=rendered,
                message_text=ex.text(config.lang),
                labels=labels,
                model=classifier_model,
                temperature=config.classifier_temperature,
                thinking_level=config.classifier_thinking_level,
            )
            disk_cache.put(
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
            return cand_idx, ex, res.intent, res.usage.total_tokens, res.estimated_usd, key

        by_cand: dict[int, list[tuple[Example, str, int, float, str]]] = collections.defaultdict(list)
        with ThreadPoolExecutor(max_workers=config.workers) as pool:
            futs = [pool.submit(eval_one, c_idx, ex, rend, ph) for c_idx, ex, rend, ph in tasks]
            for fut in as_completed(futs):
                c_idx, ex, pred, tokens, usd, key = fut.result()
                by_cand[c_idx].append((ex, pred, tokens, usd, key))

        evaluated: list[EvaluatedCandidate] = []
        for idx, (prompt, origin, gen_created, diagnosis, _rend, p_hash, p_chars, p_words) in enumerate(
            prepared
        ):
            correct = 0
            errors: list[dict] = []
            for ex, pred, tokens, usd, key in by_cand[idx]:
                if key not in run_eval_seen:
                    run_eval_seen.add(key)
                    fair_classifier_tokens += tokens
                    fair_usd += usd
                truth = ex.label(config.lang)
                if pred == truth:
                    correct += 1
                else:
                    errors.append(
                        {
                            "source_row": ex.source_row,
                            "text": ex.text(config.lang),
                            "true": truth,
                            "pred": pred,
                        }
                    )
            acc = correct / len(fold)
            fit = compute_fitness(acc, p_chars, config.length_penalty)
            evaluated.append(
                EvaluatedCandidate(
                    prompt=prompt,
                    prompt_hash=p_hash,
                    origin=origin,
                    generation_created=gen_created,
                    prompt_chars=p_chars,
                    prompt_words=p_words,
                    accuracy=round(acc, 4),
                    fitness=round(fit, 4),
                    correct=correct,
                    n_eval=len(fold),
                    errors=errors,
                    diagnosis=diagnosis,
                    fold_idx=fold_idx,
                )
            )
        return evaluated

    def select_parent(pop: list[EvaluatedCandidate]) -> EvaluatedCandidate:
        k = min(config.tournament_size, len(pop))
        contenders = rng.sample(pop, k)
        return max(contenders, key=lambda c: c.fitness)

    history: list[dict] = []
    val_curve: list[dict] = []
    seen_prompts_by_hash: dict[str, EvaluatedCandidate] = {}
    val_cache_in_run: dict[str, dict] = {}
    stop_reason = "completed_max_generations"

    def maybe_checkpoint_validation(generation: int, champion: EvaluatedCandidate) -> dict | None:
        if not config.eval_val_checkpoints:
            return None
        if champion.prompt_hash not in val_cache_in_run:
            rep = evaluate_prompt(
                prompt=champion.prompt,
                lang=config.lang,
                split="validation",
                settings=settings,
                budget=budget,
                client=client,
                model=classifier_model,
                temperature=config.classifier_temperature,
                thinking_level=config.classifier_thinking_level,
                max_workers=config.workers,
                use_cache=True,
                seed=config.seed,
                save_report=False,
                arm=f"{config.arm}_val_checkpoint",
            )
            val_cache_in_run[champion.prompt_hash] = rep
        rep = val_cache_in_run[champion.prompt_hash]
        point = {
            "generation": generation,
            "fair_total_tokens": fair_total_tokens(),
            "fair_classifier_tokens": fair_classifier_tokens,
            "fair_optimizer_tokens": fair_optimizer_tokens,
            "fair_usd": round(fair_usd, 6),
            "champion_hash": champion.prompt_hash,
            "champion_origin": champion.origin,
            "evo_accuracy": champion.accuracy,
            "evo_fitness": champion.fitness,
            "val_accuracy": rep["metrics"]["accuracy"],
            "val_macro_f1": rep["metrics"]["macro_f1"],
            "prompt_chars": champion.prompt_chars,
        }
        val_curve.append(point)
        return point

    try:
        # Generation 0: shared initial population
        init_prompts, init_gen_tokens, init_gen_usd = load_or_create_initial_population(
            client=client,
            settings=settings,
            lang=config.lang,
            labels=labels,
            seed=config.seed,
            pop_size=config.population_size,
            optimizer_model=optimizer_model,
        )
        fair_optimizer_tokens += init_gen_tokens
        fair_usd += init_gen_usd

        init_items = [
            (p, "baseline" if idx == 0 else f"init_{idx}", 0, "")
            for idx, p in enumerate(init_prompts)
        ]
        population = evaluate_batch_on_fold(init_items, fold_idx=0)
        for cand in population:
            seen_prompts_by_hash[cand.prompt_hash] = cand

        population.sort(key=lambda c: c.fitness, reverse=True)
        champ0 = population[0]
        val0 = maybe_checkpoint_validation(0, champ0)
        print(
            f"[{config.arm}/{config.lang}/s{config.seed}] gen 0: "
            f"tokens={fair_total_tokens()}/{config.max_fair_tokens} | "
            f"evo_acc={champ0.accuracy:.2%} fit={champ0.fitness:.4f} chars={champ0.prompt_chars}"
            + (f" | val_acc={val0['val_accuracy']:.2%}" if val0 else ""),
            flush=True,
        )
        history.append(
            {
                "generation": 0,
                "fold_idx": 0,
                "fair_total_tokens": fair_total_tokens(),
                "fair_classifier_tokens": fair_classifier_tokens,
                "fair_optimizer_tokens": fair_optimizer_tokens,
                "fair_usd": round(fair_usd, 6),
                "best_fitness": champ0.fitness,
                "best_accuracy": champ0.accuracy,
                "mean_fitness": round(sum(c.fitness for c in population) / len(population), 4),
                "best_hash": champ0.prompt_hash,
                "val_checkpoint": val0,
                "candidates": [
                    {
                        "hash": c.prompt_hash,
                        "origin": c.origin,
                        "accuracy": c.accuracy,
                        "fitness": c.fitness,
                        "chars": c.prompt_chars,
                    }
                    for c in population
                ],
            }
        )

        # Generations 1..max_generations
        for gen in range(1, config.max_generations + 1):
            if fair_total_tokens() >= config.max_fair_tokens:
                stop_reason = "reached_fair_token_budget"
                break

            fold_idx = gen % len(folds)
            elites = population[: config.elitism]
            est_tokens_per_cand = max(
                20_000,
                int(fair_classifier_tokens / max(1, len(seen_prompts_by_hash))),
            )
            remaining_tokens = max(0, config.max_fair_tokens - fair_total_tokens())
            max_new_cands = max(1, (remaining_tokens // est_tokens_per_cand) + 1)
            n_offspring = min(config.population_size - len(elites), max_new_cands)

            # Deterministically plan all offspring operator calls in the main thread,
            # then execute optimizer calls and fold evaluations concurrently.
            op_specs: list[tuple[str, PromptIndividual, PromptIndividual | None, list[dict], int]] = []
            for slot in range(n_offspring):
                use_reflection = config.arm == "reflective" and (slot % 2 == 1)
                slot_seed = rng.randrange(1_000_000_000)
                if use_reflection:
                    parent = select_parent(population)
                    if parent.errors:
                        err_sample = rng.sample(
                            parent.errors,
                            k=min(config.reflection_error_sample, len(parent.errors)),
                        )
                        op_specs.append(("reflective", parent.prompt, None, err_sample, slot_seed))
                    else:
                        parent_b = select_parent(population)
                        op_specs.append(("blind", parent.prompt, parent_b.prompt, [], slot_seed))
                else:
                    parent_a = select_parent(population)
                    parent_b = select_parent(population)
                    op_specs.append(("blind", parent_a.prompt, parent_b.prompt, [], slot_seed))

            def run_op(
                kind: str,
                pa: PromptIndividual,
                pb: PromptIndividual | None,
                errs: list[dict],
                slot_seed: int,
            ):
                if kind == "reflective":
                    return mutate_reflective(
                        client=client,
                        parent=pa,
                        errors=errs,
                        lang=config.lang,
                        labels=labels,
                        model=optimizer_model,
                        concise_hint=config.concise_hint,
                    )
                assert pb is not None
                return crossover_and_mutate_blind(
                    client=client,
                    parent_a=pa,
                    parent_b=pb,
                    lang=config.lang,
                    labels=labels,
                    rng=random.Random(slot_seed),
                    model=optimizer_model,
                    concise_hint=config.concise_hint,
                )

            ops_out = []
            with ThreadPoolExecutor(max_workers=min(len(op_specs), config.workers)) as pool:
                op_futs = [pool.submit(run_op, *spec) for spec in op_specs]
                for fut in op_futs:
                    ops_out.append(fut.result())

            for op in ops_out:
                fair_optimizer_tokens += op.usage.total_tokens
                fair_usd += op.estimated_usd

            if fair_total_tokens() >= config.max_fair_tokens:
                stop_reason = "reached_fair_token_budget"
                break

            batch_items: list[tuple[PromptIndividual, str, int, str]] = [
                (e.prompt, e.origin, e.generation_created, e.diagnosis) for e in elites
            ]
            for op in ops_out:
                batch_items.append((op.prompt, op.operator, gen, op.diagnosis))

            next_pop = evaluate_batch_on_fold(batch_items, fold_idx=fold_idx)
            for cand in next_pop:
                seen_prompts_by_hash[cand.prompt_hash] = cand

            if fair_total_tokens() >= config.max_fair_tokens:
                stop_reason = "reached_fair_token_budget"

            if not next_pop:
                break

            next_pop.sort(key=lambda c: c.fitness, reverse=True)
            population = next_pop
            champ = population[0]
            val_pt = maybe_checkpoint_validation(gen, champ)
            print(
                f"[{config.arm}/{config.lang}/s{config.seed}] gen {gen}: "
                f"tokens={fair_total_tokens()}/{config.max_fair_tokens} | "
                f"evo_acc={champ.accuracy:.2%} fit={champ.fitness:.4f} chars={champ.prompt_chars} "
                f"({champ.origin})"
                + (f" | val_acc={val_pt['val_accuracy']:.2%}" if val_pt else ""),
                flush=True,
            )
            history.append(
                {
                    "generation": gen,
                    "fold_idx": fold_idx,
                    "fair_total_tokens": fair_total_tokens(),
                    "fair_classifier_tokens": fair_classifier_tokens,
                    "fair_optimizer_tokens": fair_optimizer_tokens,
                    "fair_usd": round(fair_usd, 6),
                    "best_fitness": champ.fitness,
                    "best_accuracy": champ.accuracy,
                    "mean_fitness": round(sum(c.fitness for c in population) / len(population), 4),
                    "best_hash": champ.prompt_hash,
                    "val_checkpoint": val_pt,
                    "candidates": [
                        {
                            "hash": c.prompt_hash,
                            "origin": c.origin,
                            "accuracy": c.accuracy,
                            "fitness": c.fitness,
                            "chars": c.prompt_chars,
                            "diagnosis": c.diagnosis,
                        }
                        for c in population
                    ],
                }
            )

        # Protocol rule #2: choose final prompt on validation.csv among top-K candidates
        ranked_unique = sorted(
            seen_prompts_by_hash.values(), key=lambda c: c.fitness, reverse=True
        )[: config.top_k_final_validation]
        finalists: list[dict] = []
        for cand in ranked_unique:
            if cand.prompt_hash not in val_cache_in_run:
                val_cache_in_run[cand.prompt_hash] = evaluate_prompt(
                    prompt=cand.prompt,
                    lang=config.lang,
                    split="validation",
                    settings=settings,
                    budget=budget,
                    client=client,
                    model=classifier_model,
                    temperature=config.classifier_temperature,
                    thinking_level=config.classifier_thinking_level,
                    max_workers=config.workers,
                    use_cache=True,
                    seed=config.seed,
                    save_report=False,
                    arm=f"{config.arm}_finalist_val",
                )
            rep = val_cache_in_run[cand.prompt_hash]
            finalists.append(
                {
                    "prompt_hash": cand.prompt_hash,
                    "origin": cand.origin,
                    "generation_created": cand.generation_created,
                    "evo_accuracy": cand.accuracy,
                    "evo_fitness": cand.fitness,
                    "val_accuracy": rep["metrics"]["accuracy"],
                    "val_macro_f1": rep["metrics"]["macro_f1"],
                    "val_ci95": rep["metrics"]["accuracy_ci95"],
                    "prompt_chars": cand.prompt_chars,
                    "prompt_words": cand.prompt_words,
                    "prompt_blocks": cand.prompt.to_dict(),
                    "diagnosis": cand.diagnosis,
                }
            )

        # Also consider any earlier generation champion already validated
        for p_hash, rep in val_cache_in_run.items():
            if all(f["prompt_hash"] != p_hash for f in finalists) and p_hash in seen_prompts_by_hash:
                cand = seen_prompts_by_hash[p_hash]
                finalists.append(
                    {
                        "prompt_hash": p_hash,
                        "origin": cand.origin,
                        "generation_created": cand.generation_created,
                        "evo_accuracy": cand.accuracy,
                        "evo_fitness": cand.fitness,
                        "val_accuracy": rep["metrics"]["accuracy"],
                        "val_macro_f1": rep["metrics"]["macro_f1"],
                        "val_ci95": rep["metrics"]["accuracy_ci95"],
                        "prompt_chars": cand.prompt_chars,
                        "prompt_words": cand.prompt_words,
                        "prompt_blocks": cand.prompt.to_dict(),
                        "diagnosis": cand.diagnosis,
                    }
                )

        # Pick best by validation accuracy, breaking ties by macro F1 then shorter prompt
        finalists.sort(
            key=lambda f: (f["val_accuracy"], f["val_macro_f1"], -f["prompt_chars"]),
            reverse=True,
        )
        winner = finalists[0]
        winner_val_report = val_cache_in_run[winner["prompt_hash"]]

    except BudgetExceededError as exc:
        stop_reason = f"hard_budget_cap: {exc}"
        finalists = []
        winner = None
        winner_val_report = None
    finally:
        disk_cache.close()

    report = {
        "run_id": budget.run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "arm": config.arm,
        "lang": config.lang,
        "seed": config.seed,
        "stop_reason": stop_reason,
        "config": {
            "population_size": config.population_size,
            "max_generations": config.max_generations,
            "elitism": config.elitism,
            "tournament_size": config.tournament_size,
            "minibatch_per_intent": config.minibatch_per_intent,
            "max_fair_tokens": config.max_fair_tokens,
            "length_penalty": config.length_penalty,
            "classifier_model": classifier_model,
            "optimizer_model": optimizer_model,
            "classifier_temperature": config.classifier_temperature,
            "classifier_thinking_level": config.classifier_thinking_level,
        },
        "fair_budget": {
            "fair_classifier_tokens": fair_classifier_tokens,
            "fair_optimizer_tokens": fair_optimizer_tokens,
            "fair_total_tokens": fair_total_tokens(),
            "fair_usd": round(fair_usd, 6),
        },
        "actual_budget": budget.summary(),
        "validation_curve": val_curve,
        "history": history,
        "finalists": finalists,
        "selected_prompt": winner,
        "selected_validation_metrics": winner_val_report["metrics"] if winner_val_report else None,
        "selected_validation_predictions": (
            winner_val_report["predictions"] if winner_val_report else None
        ),
    }

    if save_report:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = RUNS_DIR / f"{budget.run_id}_{config.arm}_{config.lang}_seed{config.seed}.json"
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        report["report_path"] = str(out_path)

    return report
