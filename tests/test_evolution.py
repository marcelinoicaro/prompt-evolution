"""Offline unit tests for Arm B (blind), Arm C (reflective), folds, and paired stats."""

from __future__ import annotations

from pathlib import Path

from prompt_evolution.budget import BudgetTracker, TokenUsage
from prompt_evolution.client import ClassificationResult, JsonGenerationResult
from prompt_evolution.config import Settings
from prompt_evolution.data import load_split
from prompt_evolution.evolution import (
    EvolutionConfig,
    build_stratified_folds,
    run_evolution,
)
from prompt_evolution.metrics import paired_comparison


class FakeClient:
    """Deterministic fake Vertex AI client for testing evolution logic at $0 cost."""

    def __init__(self, budget: BudgetTracker) -> None:
        self.budget = budget
        self.counter = 0
        self.seen_reflection_prompts: list[str] = []

    def classify(
        self,
        *,
        system_instruction: str,
        message_text: str,
        labels: list[str],
        model: str | None = None,
        temperature: float = 0.0,
        thinking_level: str | None = "LOW",
        max_output_tokens: int = 1024,
        max_retries: int = 4,
    ) -> ClassificationResult:
        usage = TokenUsage(input_tokens=300, output_tokens=15, thought_tokens=20)
        usd = self.budget.record(model or "gemini-3.8-flash", "classify", usage)
        idx = abs(hash((system_instruction[:40], message_text))) % len(labels)
        return ClassificationResult(
            intent=labels[idx],
            raw_text=f'{{"intent": "{labels[idx]}"}}',
            model_version="fake-classifier",
            usage=usage,
            estimated_usd=usd,
        )

    def generate_json(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        response_schema: dict,
        purpose: str,
        model: str | None = None,
        temperature: float = 0.7,
        thinking_level: str | None = "LOW",
        max_output_tokens: int = 2048,
        max_retries: int = 4,
    ) -> JsonGenerationResult:
        self.counter += 1
        usage = TokenUsage(input_tokens=400, output_tokens=120, thought_tokens=50)
        usd = self.budget.record(model or "gemini-helium", purpose, usage)
        if purpose == "mutate_reflective":
            self.seen_reflection_prompts.append(user_prompt)
        data = {
            "role": f"Bank classifier v{self.counter}",
            "instructions": f"Rules iteration {self.counter}",
            "examples": "",
            "output_format": 'Return JSON {"intent": "..."}.',
        }
        if "diagnosis" in response_schema.get("properties", {}):
            data["diagnosis"] = f"Fixed boundary error #{self.counter}"
        return JsonGenerationResult(
            data=data,
            raw_text="{}",
            model_version="fake-optimizer",
            usage=usage,
            estimated_usd=usd,
        )


def test_stratified_folds_are_disjoint_and_balanced() -> None:
    evo = load_split("evolution")
    f0, f1 = build_stratified_folds(evo, "en", seed=42, per_intent=5)
    assert len(f0) == 60
    assert len(f1) == 60
    assert {e.source_row for e in f0}.isdisjoint({e.source_row for e in f1})


def test_blind_and_reflective_share_initial_pop_and_respect_protocol(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("prompt_evolution.evolution.CACHE_DIR", tmp_path)
    settings = Settings(
        project_id="fake-project",
        location="global",
        classifier_model="gemini-3.8-flash",
        optimizer_model="gemini-helium",
        total_budget_usd=40.0,
        run_budget_usd=5.0,
        ledger_path=tmp_path / "ledger.jsonl",
        eval_cache_path=tmp_path / "eval_cache.jsonl",
    )

    val_texts = {e.text_en for e in load_split("validation")}

    reports = {}
    for arm in ("blind", "reflective"):
        budget = BudgetTracker(
            ledger_path=settings.ledger_path,
            total_budget_usd=40.0,
            run_budget_usd=5.0,
            run_id=f"test_{arm}",
        )
        client = FakeClient(budget)
        cfg = EvolutionConfig(
            arm=arm,
            lang="en",
            seed=7,
            population_size=4,
            max_generations=2,
            elitism=1,
            minibatch_per_intent=1,  # 12 rows per fold for fast test
            max_fair_tokens=200_000,
            workers=2,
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
        reports[arm] = rep
        if arm == "reflective":
            assert client.seen_reflection_prompts, "Reflective arm should run reflection calls"
            for prompt_str in client.seen_reflection_prompts:
                for vt in val_texts:
                    assert vt not in prompt_str, "Validation text leaked into reflection!"

    # Both arms started from the exact same generation-0 population hashes
    g0_blind = [c["hash"] for c in reports["blind"]["history"][0]["candidates"]]
    g0_refl = [c["hash"] for c in reports["reflective"]["history"][0]["candidates"]]
    assert g0_blind == g0_refl
    assert reports["blind"]["selected_prompt"] is not None
    assert reports["reflective"]["selected_prompt"] is not None


def test_paired_comparison_mcnemar_and_bootstrap() -> None:
    preds_a = [{"source_row": i, "correct": i < 8} for i in range(10)]
    preds_b = [{"source_row": i, "correct": i < 10} for i in range(10)]
    res = paired_comparison(preds_a, preds_b, n_bootstrap=1000, seed=42)
    assert res["acc_a"] == 0.8
    assert res["acc_b"] == 1.0
    assert res["discordant_a_only"] == 0
    assert res["discordant_b_only"] == 2
    assert res["mcnemar_exact_p"] == 0.5
