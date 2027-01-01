"""Offline unit tests for Phase 2 abstention metrics and dry-run cost estimator."""

from __future__ import annotations

from prompt_evolution.metrics import compute_abstention_metrics


def test_compute_abstention_metrics_policies_and_costs() -> None:
    records = [
        {"true": "a", "pred": "a", "runner_up": "b", "confidence": "high", "should_escalate": False},
        {"true": "a", "pred": "a", "runner_up": "b", "confidence": "high", "should_escalate": False},
        {"true": "b", "pred": "a", "runner_up": "b", "confidence": "low", "should_escalate": True},
        {"true": "c", "pred": "a", "runner_up": "b", "confidence": "medium", "should_escalate": False},
    ]
    m = compute_abstention_metrics(records, error_penalties=(3.0, 5.0))
    assert m["forced_top1_accuracy"] == 0.5
    assert m["top2_recall"] == 0.75
    # Forced 3x cost: 2 errors * 3 / 4 = 1.5
    assert m["forced_routing_costs"]["cost_err_3x"] == 1.5
    # High-conf-only policy: 2 auto-routed (both right -> 100% selective acc, 50% coverage),
    # 2 escalated (cost = 2 * 1.0 / 4 = 0.5, beats forced 1.5!)
    hc = m["policy_high_conf_only"]
    assert hc["coverage"] == 0.5
    assert hc["selective_accuracy"] == 1.0
    assert hc["cost_err_3x"] == 0.5
    assert hc["cost_err_5x"] == 0.5
    # Model explicit escalation flag: 1 escalated (true=b, runner_up=b -> 100% escalated top-2 recall)
    es = m["policy_should_escalate"]
    assert es["escalated_count"] == 1
    assert es["escalated_top2_recall"] == 1.0
