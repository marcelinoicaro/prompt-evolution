"""Vertex AI Gemini client wrapper with ADC-only auth, retries, and budget tracking."""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass

from google import genai
from google.genai import errors, types

from prompt_evolution.budget import BudgetExceededError, BudgetTracker, TokenUsage
from prompt_evolution.config import Settings


@dataclass(frozen=True)
class ClassificationResult:
    intent: str
    raw_text: str
    model_version: str
    usage: TokenUsage
    estimated_usd: float


@dataclass(frozen=True)
class CalibratedClassificationResult:
    intent: str
    runner_up: str
    confidence: str
    should_escalate: bool
    raw_text: str
    model_version: str
    usage: TokenUsage
    estimated_usd: float


@dataclass(frozen=True)
class JsonGenerationResult:
    data: dict
    raw_text: str
    model_version: str
    usage: TokenUsage
    estimated_usd: float


class VertexGeminiClient:
    """Thin, security-hardened wrapper around google-genai on Vertex AI (ADC only)."""

    def __init__(
        self,
        settings: Settings,
        budget: BudgetTracker,
        request_timeout_ms: int = 60_000,
    ) -> None:
        self.settings = settings
        self.budget = budget
        # Strictly Vertex AI via ADC — never passes an API key.
        # Explicit HTTP timeout prevents hung sockets from stalling worker pools.
        self._client = genai.Client(
            vertexai=True,
            project=settings.project_id,
            location=settings.location,
            http_options=types.HttpOptions(timeout=request_timeout_ms),
        )

    def _extract_usage(self, response: types.GenerateContentResponse) -> TokenUsage:
        meta = response.usage_metadata
        if meta is None:
            return TokenUsage()
        return TokenUsage(
            input_tokens=int(getattr(meta, "prompt_token_count", 0) or 0),
            cached_input_tokens=int(getattr(meta, "cached_content_token_count", 0) or 0),
            output_tokens=int(getattr(meta, "candidates_token_count", 0) or 0),
            thought_tokens=int(getattr(meta, "thoughts_token_count", 0) or 0),
        )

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
        max_retries: int = 8,
    ) -> ClassificationResult:
        target_model = model or self.settings.classifier_model
        schema = {
            "type": "OBJECT",
            "properties": {
                "intent": {
                    "type": "STRING",
                    "enum": labels,
                }
            },
            "required": ["intent"],
        }

        config_kwargs: dict = {
            "system_instruction": system_instruction,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
            "response_mime_type": "application/json",
            "response_schema": schema,
        }
        if thinking_level is not None:
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=types.ThinkingLevel(thinking_level)
            )

        config = types.GenerateContentConfig(**config_kwargs)

        last_err: Exception | None = None
        for attempt in range(max_retries):
            self.budget.check_can_spend()
            try:
                response = self._client.models.generate_content(
                    model=target_model,
                    contents=message_text,
                    config=config,
                )
                usage = self._extract_usage(response)
                usd = self.budget.record(target_model, "classify", usage)
                raw_text = (response.text or "").strip()
                intent = self._parse_intent(raw_text, labels)
                model_version = str(getattr(response, "model_version", "") or target_model)
                return ClassificationResult(
                    intent=intent,
                    raw_text=raw_text,
                    model_version=model_version,
                    usage=usage,
                    estimated_usd=usd,
                )
            except errors.APIError as exc:
                last_err = exc
                status = getattr(exc, "code", None)
                if status in (408, 429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                    delay = min(2.0 ** (attempt + 1), 45.0) + random.uniform(0.5, 2.5)
                    time.sleep(delay)
                    continue
                raise
            except BudgetExceededError:
                raise
            except Exception as exc:
                last_err = exc
                if attempt + 1 < max_retries:
                    time.sleep(min(2.0 ** attempt, 16.0) + random.uniform(0.0, 0.5))
                    continue
                raise

        raise RuntimeError(f"Classification failed after {max_retries} retries: {last_err}")

    @staticmethod
    def _parse_intent(raw_text: str, labels: list[str]) -> str:
        try:
            data = json.loads(raw_text)
            if isinstance(data, dict) and isinstance(data.get("intent"), str):
                candidate = data["intent"].strip()
                if candidate in labels:
                    return candidate
        except json.JSONDecodeError:
            pass
        for label in labels:
            if label in raw_text:
                return label
        return "__INVALID__"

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
        max_retries: int = 8,
    ) -> JsonGenerationResult:
        """Structured JSON generation used by genetic operators (crossover/mutation/reflection)."""
        target_model = model or self.settings.optimizer_model
        config_kwargs: dict = {
            "system_instruction": system_instruction,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
            "response_mime_type": "application/json",
            "response_schema": response_schema,
        }
        if thinking_level is not None:
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=types.ThinkingLevel(thinking_level)
            )
        config = types.GenerateContentConfig(**config_kwargs)

        last_err: Exception | None = None
        for attempt in range(max_retries):
            self.budget.check_can_spend()
            try:
                response = self._client.models.generate_content(
                    model=target_model,
                    contents=user_prompt,
                    config=config,
                )
                usage = self._extract_usage(response)
                usd = self.budget.record(target_model, purpose, usage)
                raw_text = (response.text or "").strip()
                data = json.loads(raw_text)
                if not isinstance(data, dict):
                    raise TypeError(f"Expected JSON object, got {type(data).__name__}")
                model_version = str(getattr(response, "model_version", "") or target_model)
                return JsonGenerationResult(
                    data=data,
                    raw_text=raw_text,
                    model_version=model_version,
                    usage=usage,
                    estimated_usd=usd,
                )
            except (errors.APIError, json.JSONDecodeError, TypeError) as exc:
                last_err = exc
                status = getattr(exc, "code", None)
                retryable = isinstance(exc, (json.JSONDecodeError, TypeError)) or status in (
                    408,
                    429,
                    500,
                    502,
                    503,
                    504,
                )
                if retryable and attempt + 1 < max_retries:
                    delay = min(2.0 ** (attempt + 1), 45.0) + random.uniform(0.5, 2.5)
                    time.sleep(delay)
                    continue
                raise
            except BudgetExceededError:
                raise
            except Exception as exc:
                last_err = exc
                if attempt + 1 < max_retries:
                    time.sleep(min(2.0 ** attempt, 16.0) + random.uniform(0.0, 0.5))
                    continue
                raise

        raise RuntimeError(f"JSON generation ({purpose}) failed after {max_retries} retries: {last_err}")

    def classify_calibrated(
        self,
        *,
        system_instruction: str,
        message_text: str,
        labels: list[str],
        model: str | None = None,
        temperature: float = 0.0,
        thinking_level: str | None = "LOW",
        max_output_tokens: int = 1024,
        max_retries: int = 8,
    ) -> CalibratedClassificationResult:
        """Calibrated classification returning top-2 intents, confidence, and escalation flag."""
        target_model = model or self.settings.classifier_model
        schema = {
            "type": "OBJECT",
            "properties": {
                "intent": {"type": "STRING", "enum": labels},
                "runner_up": {"type": "STRING", "enum": labels},
                "confidence": {"type": "STRING", "enum": ["high", "medium", "low"]},
                "should_escalate": {"type": "BOOLEAN"},
            },
            "required": ["intent", "runner_up", "confidence", "should_escalate"],
        }
        augmented_system = (
            system_instruction
            + "\n\nFor calibrated routing, return JSON with keys: "
            '"intent" (best label), "runner_up" (second most plausible label), '
            '"confidence" ("high", "medium", or "low"), and "should_escalate" '
            "(true when the message is genuinely ambiguous between two or more intents)."
        )
        config_kwargs: dict = {
            "system_instruction": augmented_system,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
            "response_mime_type": "application/json",
            "response_schema": schema,
        }
        if thinking_level is not None:
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=types.ThinkingLevel(thinking_level)
            )
        config = types.GenerateContentConfig(**config_kwargs)

        last_err: Exception | None = None
        for attempt in range(max_retries):
            self.budget.check_can_spend()
            try:
                response = self._client.models.generate_content(
                    model=target_model,
                    contents=message_text,
                    config=config,
                )
                usage = self._extract_usage(response)
                usd = self.budget.record(target_model, "classify_calibrated", usage)
                raw_text = (response.text or "").strip()
                data = json.loads(raw_text)
                if not isinstance(data, dict):
                    raise TypeError(f"Expected JSON object, got {type(data).__name__}")
                intent = str(data.get("intent", "")).strip()
                runner_up = str(data.get("runner_up", "")).strip()
                confidence = str(data.get("confidence", "low")).strip().lower()
                should_escalate = bool(data.get("should_escalate", False))
                if intent not in labels:
                    intent = "__INVALID__"
                if runner_up not in labels:
                    runner_up = "__INVALID__"
                if confidence not in ("high", "medium", "low"):
                    confidence = "low"
                model_version = str(getattr(response, "model_version", "") or target_model)
                return CalibratedClassificationResult(
                    intent=intent,
                    runner_up=runner_up,
                    confidence=confidence,
                    should_escalate=should_escalate,
                    raw_text=raw_text,
                    model_version=model_version,
                    usage=usage,
                    estimated_usd=usd,
                )
            except (errors.APIError, json.JSONDecodeError, TypeError) as exc:
                last_err = exc
                status = getattr(exc, "code", None)
                retryable = isinstance(exc, (json.JSONDecodeError, TypeError)) or status in (
                    408,
                    429,
                    500,
                    502,
                    503,
                    504,
                )
                if retryable and attempt + 1 < max_retries:
                    delay = min(2.0 ** (attempt + 1), 45.0) + random.uniform(0.5, 2.5)
                    time.sleep(delay)
                    continue
                raise
            except BudgetExceededError:
                raise
            except Exception as exc:
                last_err = exc
                if attempt + 1 < max_retries:
                    delay = min(2.0 ** (attempt + 1), 45.0) + random.uniform(0.5, 2.5)
                    time.sleep(delay)
                    continue
                raise

        raise RuntimeError(
            f"Calibrated classification failed after {max_retries} retries: {last_err}"
        )
