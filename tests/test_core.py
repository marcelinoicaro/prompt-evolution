"""Unit tests for protocol guardrails, budget hard caps, metrics, and prompt rendering."""

from __future__ import annotations

from pathlib import Path

import pytest

from prompt_evolution.budget import BudgetExceededError, BudgetTracker, TokenUsage
from prompt_evolution.data import intent_labels, load_split
from prompt_evolution.metrics import compute_metrics
from prompt_evolution.prompts import get_baseline_prompt


def test_test_split_requires_explicit_opt_in() -> None:
    with pytest.raises(PermissionError):
        load_split("test")
    rows = load_split("test", allow_test=True)
    assert len(rows) == 479


def test_evolution_and_validation_splits_are_balanced() -> None:
    for split in ("evolution", "validation"):
        rows = load_split(split)
        assert len(rows) == 120
    assert len(intent_labels("en")) == 12
    assert len(intent_labels("pt")) == 12


def test_budget_tracker_enforces_run_and_project_caps(tmp_path: Path) -> None:
    ledger = tmp_path / "spend.jsonl"
    tracker = BudgetTracker(
        ledger_path=ledger,
        total_budget_usd=1.0,
        run_budget_usd=0.5,
        run_id="r1",
    )
    tracker.check_can_spend()
    # 1M input tokens on gemini-3.8-flash = $1.50 > both caps
    tracker.record("gemini-3.8-flash", "classify", TokenUsage(input_tokens=400_000))
    with pytest.raises(BudgetExceededError):
        tracker.check_can_spend()

    # Second run loads prior spend ($0.60) from ledger and enforces cumulative cap ($1.00)
    tracker2 = BudgetTracker(
        ledger_path=ledger,
        total_budget_usd=1.0,
        run_budget_usd=1.0,
        run_id="r2",
    )
    tracker2.check_can_spend()
    tracker2.record("gemini-3.8-flash", "classify", TokenUsage(input_tokens=300_000))
    with pytest.raises(BudgetExceededError):
        tracker2.check_can_spend()


def test_compute_metrics() -> None:
    labels = ["a", "b"]
    m = compute_metrics(["a", "a", "b", "b"], ["a", "b", "b", "b"], labels)
    assert m["correct"] == 3
    assert m["accuracy"] == 0.75
    assert m["confusion_matrix"]["a"]["b"] == 1
    assert m["top_confusions"] == [{"true": "a", "pred": "b", "count": 1}]


def test_baseline_prompts_include_all_labels() -> None:
    for lang in ("en", "pt"):
        labels = intent_labels(lang)
        rendered = get_baseline_prompt(lang).render(labels)
        for label in labels:
            assert label in rendered
