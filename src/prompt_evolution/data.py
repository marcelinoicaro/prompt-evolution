"""Dataset loaders with protocol guardrails (test.csv requires explicit opt-in)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from prompt_evolution.config import DATA_DIR

Language = Literal["en", "pt"]
Split = Literal["evolution", "validation", "test"]


@dataclass(frozen=True)
class IntentSpec:
    en: str
    pt: str

    def for_lang(self, lang: Language) -> str:
        return self.en if lang == "en" else self.pt


@dataclass(frozen=True)
class Example:
    source_row: int
    text_en: str
    text_pt: str
    intent_en: str
    intent_pt: str

    def text(self, lang: Language) -> str:
        return self.text_en if lang == "en" else self.text_pt

    def label(self, lang: Language) -> str:
        return self.intent_en if lang == "en" else self.intent_pt


def load_intents(data_dir: Path = DATA_DIR) -> list[IntentSpec]:
    with (data_dir / "intents.csv").open("r", encoding="utf-8", newline="") as f:
        return [IntentSpec(en=r["intent"], pt=r["intent_pt"]) for r in csv.DictReader(f)]


def intent_labels(lang: Language, data_dir: Path = DATA_DIR) -> list[str]:
    return [spec.for_lang(lang) for spec in load_intents(data_dir)]


def load_split(
    split: Split,
    *,
    allow_test: bool = False,
    data_dir: Path = DATA_DIR,
) -> list[Example]:
    if split == "test" and not allow_test:
        raise PermissionError(
            "Protocol violation: test.csv must only be evaluated once on final prompts. "
            "Pass allow_test=True explicitly for final evaluation."
        )
    path = data_dir / f"{split}.csv"
    with path.open("r", encoding="utf-8", newline="") as f:
        return [
            Example(
                source_row=int(r["source_row"]),
                text_en=r["text_en"],
                text_pt=r["text_pt"],
                intent_en=r["intent"],
                intent_pt=r["intent_pt"],
            )
            for r in csv.DictReader(f)
        ]
