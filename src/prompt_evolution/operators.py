"""LLM-powered genetic operators: initialization, blind crossover/mutation, and GEPA reflection."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass

from prompt_evolution.budget import TokenUsage
from prompt_evolution.client import VertexGeminiClient
from prompt_evolution.data import Language
from prompt_evolution.prompts import PromptIndividual

BLOCK_NAMES = ("role", "instructions", "examples", "output_format")

PROMPT_BLOCKS_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "role": {"type": "STRING"},
        "instructions": {"type": "STRING"},
        "examples": {"type": "STRING"},
        "output_format": {"type": "STRING"},
    },
    "required": ["role", "instructions", "examples", "output_format"],
}

REFLECTIVE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "diagnosis": {"type": "STRING"},
        "role": {"type": "STRING"},
        "instructions": {"type": "STRING"},
        "examples": {"type": "STRING"},
        "output_format": {"type": "STRING"},
    },
    "required": ["diagnosis", "role", "instructions", "examples", "output_format"],
}


@dataclass(frozen=True)
class OperatorOutput:
    prompt: PromptIndividual
    operator: str
    usage: TokenUsage
    estimated_usd: float
    model_version: str
    diagnosis: str = ""
    target_block: str = ""


def _lang_name(lang: Language) -> str:
    return "English" if lang == "en" else "Brazilian Portuguese"


def _to_individual(data: dict) -> PromptIndividual:
    return PromptIndividual(
        role=str(data.get("role", "")).strip(),
        instructions=str(data.get("instructions", "")).strip(),
        examples=str(data.get("examples", "")).strip(),
        output_format=str(data.get("output_format", "")).strip(),
    )


def generate_initial_variant(
    *,
    client: VertexGeminiClient,
    baseline: PromptIndividual,
    lang: Language,
    labels: list[str],
    variant_index: int,
    model: str | None = None,
    temperature: float = 0.8,
) -> OperatorOutput:
    """Create a diverse initial population variant from the baseline (blind to any data)."""
    strategies = [
        "Focus on sharp boundary definitions between confusing intent pairs.",
        "Use a concise step-by-step decision checklist (channel -> state -> intent).",
        "Include 3-4 short, synthetic, representative few-shot examples in the examples block.",
        "Emphasize semantic cues distinguishing pending, declined, failed, and reverted states.",
        "Adopt a minimal, ultra-concise instruction style avoiding redundancy.",
        "Structure instructions as a lookup table mapping customer symptoms to exact labels.",
        "Highlight edge cases between transfers, top-ups, and card payments.",
    ]
    strategy = strategies[(variant_index - 1) % len(strategies)]
    system = (
        f"You are a prompt engineer designing system prompts in {_lang_name(lang)} "
        "for a 12-class banking intent classifier.\n"
        "Return a JSON object with four blocks: role, instructions, examples, output_format.\n"
        "Do NOT include the full label list verbatim inside the blocks — the runtime injects "
        "the allowed labels automatically. Keep the combined text of all 4 blocks compact "
        "(target <= 1,500 characters total; prefer crisp, high-signal rules over verbose prose)."
    )
    user = (
        f"Task language: {_lang_name(lang)}\n"
        f"Allowed labels (for reference): {', '.join(labels)}\n"
        f"Variation direction: {strategy}\n\n"
        f"Baseline prompt blocks:\n{json.dumps(baseline.to_dict(), indent=2, ensure_ascii=False)}\n\n"
        "Produce one distinct, well-crafted prompt variant in the same language."
    )
    res = client.generate_json(
        system_instruction=system,
        user_prompt=user,
        response_schema=PROMPT_BLOCKS_SCHEMA,
        purpose="init_variant",
        model=model,
        temperature=temperature,
    )
    return OperatorOutput(
        prompt=_to_individual(res.data),
        operator="init_variant",
        usage=res.usage,
        estimated_usd=res.estimated_usd,
        model_version=res.model_version,
    )


def crossover_and_mutate_blind(
    *,
    client: VertexGeminiClient,
    parent_a: PromptIndividual,
    parent_b: PromptIndividual,
    lang: Language,
    labels: list[str],
    rng: random.Random,
    model: str | None = None,
    temperature: float = 0.7,
    concise_hint: bool = True,
) -> OperatorOutput:
    """EvoPrompt-style blind genetic operator: recombine two parents and mutate one block."""
    target_block = rng.choice(BLOCK_NAMES)
    length_rule = (
        "Keep the combined text of all 4 blocks compact (target <= 1,500 characters total) "
        if concise_hint
        else "Write as much detail as you believe improves classification accuracy "
    )
    system = (
        f"You are acting as a genetic crossover and mutation operator for prompts in {_lang_name(lang)}.\n"
        "Combine the strongest ideas from Parent A and Parent B into a single coherent child prompt "
        "with blocks: role, instructions, examples, output_format.\n"
        f"In addition, creatively mutate the '{target_block}' block to explore a better formulation.\n"
        f"{length_rule}and write in the target language. Do NOT embed the full allowed-label list "
        "(it is injected automatically at runtime)."
    )
    user = (
        f"Task language: {_lang_name(lang)}\n"
        f"Allowed labels (for reference): {', '.join(labels)}\n"
        f"Block to mutate: {target_block}\n\n"
        f"Parent A:\n{json.dumps(parent_a.to_dict(), indent=2, ensure_ascii=False)}\n\n"
        f"Parent B:\n{json.dumps(parent_b.to_dict(), indent=2, ensure_ascii=False)}\n\n"
        "Return the child prompt blocks as JSON."
    )
    res = client.generate_json(
        system_instruction=system,
        user_prompt=user,
        response_schema=PROMPT_BLOCKS_SCHEMA,
        purpose="crossover_blind",
        model=model,
        temperature=temperature,
    )
    return OperatorOutput(
        prompt=_to_individual(res.data),
        operator="crossover_blind",
        usage=res.usage,
        estimated_usd=res.estimated_usd,
        model_version=res.model_version,
        target_block=target_block,
    )


def mutate_reflective(
    *,
    client: VertexGeminiClient,
    parent: PromptIndividual,
    errors: list[dict],
    lang: Language,
    labels: list[str],
    model: str | None = None,
    temperature: float = 0.5,
    concise_hint: bool = True,
) -> OperatorOutput:
    """GEPA-style reflective mutation: diagnose concrete errors on evolution.csv and fix the prompt."""
    length_rule = (
        "Keep the combined text of all 4 blocks compact (target <= 1,500 characters total; avoid bloat) "
        if concise_hint
        else "Include as much guidance or examples as you believe helps accuracy "
    )
    system = (
        f"You are a reflective prompt optimizer working in {_lang_name(lang)} (GEPA style).\n"
        "You will inspect a parent prompt and concrete misclassifications it made on training examples.\n"
        "1. Write a brief 'diagnosis' explaining the root cause of these confusion patterns.\n"
        "2. Propose an improved prompt (role, instructions, examples, output_format) that fixes "
        "those general decision boundaries WITHOUT memorizing the specific input sentences.\n"
        f"{length_rule}and write all blocks in the target language. "
        "Do NOT paste the full allowed-label list (it is injected automatically at runtime)."
    )
    formatted_errors = [
        {
            "message": e["text"],
            "expected_intent": e["true"],
            "predicted_intent": e["pred"],
        }
        for e in errors
    ]
    user = (
        f"Task language: {_lang_name(lang)}\n"
        f"Allowed labels (for reference): {', '.join(labels)}\n\n"
        f"Current prompt blocks:\n{json.dumps(parent.to_dict(), indent=2, ensure_ascii=False)}\n\n"
        f"Misclassifications observed on evolution set:\n"
        f"{json.dumps(formatted_errors, indent=2, ensure_ascii=False)}\n\n"
        "Diagnose the errors and return the revised prompt blocks as JSON."
    )
    res = client.generate_json(
        system_instruction=system,
        user_prompt=user,
        response_schema=REFLECTIVE_SCHEMA,
        purpose="mutate_reflective",
        model=model,
        temperature=temperature,
    )
    return OperatorOutput(
        prompt=_to_individual(res.data),
        operator="mutate_reflective",
        usage=res.usage,
        estimated_usd=res.estimated_usd,
        model_version=res.model_version,
        diagnosis=str(res.data.get("diagnosis", "")).strip(),
    )
