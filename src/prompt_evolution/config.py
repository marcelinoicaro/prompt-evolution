"""Configuration and conservative Vertex AI pricing tables.

Security: authentication is strictly Vertex AI + Application Default Credentials (ADC).
API keys are never used or accepted.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
CACHE_DIR = REPO_ROOT / ".cache"
RUNS_DIR = REPO_ROOT / "runs"


@dataclass(frozen=True)
class ModelPricing:
    """USD cost per 1,000,000 tokens (conservative standard rates)."""

    input_per_1m: float
    output_per_1m: float  # applies to candidates + thoughts tokens
    cached_input_per_1m: float


# Conservative standard Vertex AI pricing (USD per 1M tokens).
# Using standard rates prevents underestimating spend after promotional periods.
MODEL_PRICING: dict[str, ModelPricing] = {
    "gemini-3.8-flash": ModelPricing(
        input_per_1m=1.50,
        output_per_1m=7.50,
        cached_input_per_1m=0.075,
    ),
    "gemini-helium": ModelPricing(
        input_per_1m=1.50,
        output_per_1m=7.50,
        cached_input_per_1m=0.075,
    ),
}

DEFAULT_PRICING = ModelPricing(
    input_per_1m=2.00,
    output_per_1m=10.00,
    cached_input_per_1m=0.20,
)


def get_model_pricing(model: str) -> ModelPricing:
    return MODEL_PRICING.get(model, DEFAULT_PRICING)


@dataclass(frozen=True)
class Settings:
    project_id: str
    location: str
    classifier_model: str
    optimizer_model: str
    total_budget_usd: float
    run_budget_usd: float
    ledger_path: Path = CACHE_DIR / "spend_ledger.jsonl"
    eval_cache_path: Path = CACHE_DIR / "eval_cache.jsonl"


def load_settings(env_file: Path | None = None) -> Settings:
    load_dotenv(env_file or (REPO_ROOT / ".env"), override=False)

    project_id = os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
    if not project_id or project_id == "your-gcp-project-id":
        raise ValueError(
            "GOOGLE_CLOUD_PROJECT is not configured. Copy .env.example to .env "
            "and set your Google Cloud project ID."
        )

    location = os.environ.get("GOOGLE_CLOUD_LOCATION", "global").strip()
    classifier_model = os.environ.get("CLASSIFIER_MODEL", "gemini-3.8-flash").strip()
    optimizer_model = os.environ.get("OPTIMIZER_MODEL", "gemini-helium").strip()
    total_budget_usd = float(os.environ.get("TOTAL_BUDGET_USD", "40.0"))
    run_budget_usd = float(os.environ.get("RUN_BUDGET_USD", "5.0"))

    if total_budget_usd <= 0 or run_budget_usd <= 0:
        raise ValueError("Budget limits must be positive numbers.")

    return Settings(
        project_id=project_id,
        location=location,
        classifier_model=classifier_model,
        optimizer_model=optimizer_model,
        total_budget_usd=total_budget_usd,
        run_budget_usd=run_budget_usd,
    )
