"""Prompt evaluator with append-only JSONL disk cache and full protocol logging."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from prompt_evolution.budget import BudgetTracker
from prompt_evolution.client import VertexGeminiClient
from prompt_evolution.config import RUNS_DIR, Settings
from prompt_evolution.data import Example, Language, Split, intent_labels, load_split
from prompt_evolution.metrics import compute_metrics
from prompt_evolution.prompts import PromptIndividual

_CACHE_FILE_LOCK = threading.Lock()


class EvalCache:
    """Thread-safe JSONL cache keyed by (model, temperature, thinking_level, prompt_hash, lang, row)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = _CACHE_FILE_LOCK
        self._entries: dict[str, dict] = {}
        with self._lock:
            if self.path.exists():
                with self.path.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        key = row.get("cache_key")
                        if key:
                            self._entries[key] = row

    def get(self, key: str) -> dict | None:
        with self._lock:
            row = self._entries.get(key)
            if row is None:
                return None
            return {**row, "from_cache": True}

    def put(self, key: str, record: dict) -> None:
        payload = {
            "cache_key": key,
            **record,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with self._lock:
            self._entries[key] = payload
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def close(self) -> None:
        return None


def evaluate_prompt(
    *,
    prompt: PromptIndividual,
    lang: Language,
    split: Split,
    settings: Settings,
    budget: BudgetTracker,
    client: VertexGeminiClient,
    model: str | None = None,
    temperature: float = 0.0,
    thinking_level: str | None = "LOW",
    max_workers: int = 8,
    use_cache: bool = True,
    allow_test: bool = False,
    limit: int | None = None,
    seed: int = 42,
    save_report: bool = True,
    arm: str = "baseline",
) -> dict:
    examples: list[Example] = load_split(split, allow_test=allow_test)
    if limit is not None:
        examples = examples[:limit]

    labels = intent_labels(lang)
    target_model = model or settings.classifier_model
    rendered_prompt = prompt.render(labels)
    prompt_hash = prompt.content_hash()

    cache = EvalCache(settings.eval_cache_path) if use_cache else None

    def make_key(source_row: int) -> str:
        return (
            f"{target_model}|t={temperature}|tl={thinking_level}|"
            f"{prompt_hash}|{lang}|{source_row}"
        )

    def eval_one(ex: Example) -> dict:
        key = make_key(ex.source_row)
        if cache is not None:
            cached = cache.get(key)
            if cached is not None:
                return {
                    "source_row": ex.source_row,
                    "true": ex.label(lang),
                    "pred": cached["intent"],
                    "correct": ex.label(lang) == cached["intent"],
                    "model_version": cached["model_version"],
                    "from_cache": True,
                }

        res = client.classify(
            system_instruction=rendered_prompt,
            message_text=ex.text(lang),
            labels=labels,
            model=target_model,
            temperature=temperature,
            thinking_level=thinking_level,
        )
        if cache is not None:
            cache.put(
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
        return {
            "source_row": ex.source_row,
            "true": ex.label(lang),
            "pred": res.intent,
            "correct": ex.label(lang) == res.intent,
            "model_version": res.model_version,
            "from_cache": False,
        }

    records_by_row: dict[int, dict] = {}
    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(eval_one, ex): ex.source_row for ex in examples}
            for fut in as_completed(futures):
                rec = fut.result()
                records_by_row[rec["source_row"]] = rec
    finally:
        if cache is not None:
            cache.close()

    ordered = [records_by_row[ex.source_row] for ex in examples]
    y_true = [r["true"] for r in ordered]
    y_pred = [r["pred"] for r in ordered]
    metrics = compute_metrics(y_true, y_pred, labels)
    model_versions = sorted({r["model_version"] for r in ordered})
    cache_hits = sum(1 for r in ordered if r["from_cache"])

    report = {
        "run_id": budget.run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "arm": arm,
        "lang": lang,
        "split": split,
        "model": target_model,
        "model_versions_observed": model_versions,
        "location": settings.location,
        "temperature": temperature,
        "thinking_level": thinking_level,
        "seed": seed,
        "cache_hits": cache_hits,
        "prompt_hash": prompt_hash,
        "prompt_blocks": prompt.to_dict(),
        "prompt_chars": prompt.char_length(labels),
        "prompt_words": prompt.word_count(labels),
        "metrics": metrics,
        "budget": budget.summary(),
        "predictions": ordered,
    }

    if save_report:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = RUNS_DIR / f"{budget.run_id}_{arm}_{split}_{lang}.json"
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        report["report_path"] = str(out_path)

    return report
