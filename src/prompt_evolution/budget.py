"""Thread-safe local hard spending cap and persistent spend ledger.

GCP Billing Budgets only send delayed alerts; this module enforces a strict
hard stop locally before any call can exceed the per-run or cumulative project cap.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from prompt_evolution.config import get_model_pricing


class BudgetExceededError(RuntimeError):
    """Raised when a run or cumulative project spending cap is reached."""


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0

    @property
    def billable_input_tokens(self) -> int:
        return max(0, self.input_tokens - self.cached_input_tokens)

    @property
    def billable_output_tokens(self) -> int:
        return self.output_tokens + self.thought_tokens

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.thought_tokens

    def estimate_usd(self, model: str) -> float:
        pricing = get_model_pricing(model)
        return (
            (self.billable_input_tokens / 1_000_000.0) * pricing.input_per_1m
            + (self.cached_input_tokens / 1_000_000.0) * pricing.cached_input_per_1m
            + (self.billable_output_tokens / 1_000_000.0) * pricing.output_per_1m
        )


class BudgetTracker:
    """Tracks per-run and cumulative USD + token spend with hard enforcement."""

    def __init__(
        self,
        ledger_path: Path,
        total_budget_usd: float,
        run_budget_usd: float,
        run_id: str,
        max_run_tokens: int | None = None,
    ) -> None:
        self.ledger_path = ledger_path
        self.total_budget_usd = total_budget_usd
        self.run_budget_usd = run_budget_usd
        self.run_id = run_id
        self.max_run_tokens = max_run_tokens
        self._lock = threading.Lock()

        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self._prior_project_usd = self._load_prior_spend()

        self.run_usd: float = 0.0
        self.run_calls: int = 0
        self.run_input_tokens: int = 0
        self.run_cached_tokens: int = 0
        self.run_output_tokens: int = 0
        self.run_thought_tokens: int = 0

    def _load_prior_spend(self) -> float:
        if not self.ledger_path.exists():
            return 0.0
        total = 0.0
        with self.ledger_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                total += float(record.get("estimated_usd", 0.0))
        return total

    @property
    def cumulative_project_usd(self) -> float:
        return self._prior_project_usd + self.run_usd

    @property
    def run_total_tokens(self) -> int:
        return self.run_input_tokens + self.run_output_tokens + self.run_thought_tokens

    def check_can_spend(self) -> None:
        with self._lock:
            if self.cumulative_project_usd >= self.total_budget_usd:
                raise BudgetExceededError(
                    f"Cumulative project cap reached: ${self.cumulative_project_usd:.4f} "
                    f">= ${self.total_budget_usd:.2f} USD."
                )
            if self.run_usd >= self.run_budget_usd:
                raise BudgetExceededError(
                    f"Per-run cap reached: ${self.run_usd:.4f} >= ${self.run_budget_usd:.2f} USD."
                )
            if self.max_run_tokens is not None and self.run_total_tokens >= self.max_run_tokens:
                raise BudgetExceededError(
                    f"Per-run token cap reached: {self.run_total_tokens} >= {self.max_run_tokens}."
                )

    def record(self, model: str, purpose: str, usage: TokenUsage) -> float:
        usd = usage.estimate_usd(model)
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "model": model,
            "purpose": purpose,
            "input_tokens": usage.input_tokens,
            "cached_input_tokens": usage.cached_input_tokens,
            "output_tokens": usage.output_tokens,
            "thought_tokens": usage.thought_tokens,
            "total_tokens": usage.total_tokens,
            "estimated_usd": round(usd, 8),
        }
        with self._lock:
            self.run_usd += usd
            self.run_calls += 1
            self.run_input_tokens += usage.input_tokens
            self.run_cached_tokens += usage.cached_input_tokens
            self.run_output_tokens += usage.output_tokens
            self.run_thought_tokens += usage.thought_tokens
            with self.ledger_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        return usd

    def summary(self) -> dict[str, float | int]:
        with self._lock:
            return {
                "api_calls": self.run_calls,
                "input_tokens": self.run_input_tokens,
                "cached_input_tokens": self.run_cached_tokens,
                "output_tokens": self.run_output_tokens,
                "thought_tokens": self.run_thought_tokens,
                "total_tokens": self.run_total_tokens,
                "run_usd": round(self.run_usd, 6),
                "cumulative_project_usd": round(self.cumulative_project_usd, 6),
                "remaining_project_usd": round(
                    max(0.0, self.total_budget_usd - self.cumulative_project_usd), 6
                ),
            }
