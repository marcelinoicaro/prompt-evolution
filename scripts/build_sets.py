"""Build aligned English and Portuguese Banking77 subsets for prompt-evolution.

Usage: python build_sets.py EN_TRAIN EN_TEST PT_TRAIN PT_TEST OUT_DIR

Both languages use the same rows. source_row is the 0-based row in the original
CSV. A training row is dropped when its text, in either language, repeats a test
text or an earlier training text (case and punctuation ignored).
"""
import collections
import csv
import random
import re
import sys
from pathlib import Path

SEED = 42
PER_INTENT = 10  # per split (evolution, validation)
INTENTS = [
    "transfer_timing", "pending_transfer", "balance_not_updated_after_bank_transfer",
    "transfer_not_received_by_recipient", "declined_transfer", "failed_transfer",
    "beneficiary_not_allowed", "pending_top_up", "top_up_failed", "top_up_reverted",
    "declined_card_payment", "reverted_card_payment?",
]
FIELDS = ["source_row", "text_en", "text_pt", "intent", "intent_pt"]


def norm(text):
    return re.sub(r"\W+", " ", text.lower()).strip()


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load(en_path, pt_path):
    en = read(en_path)
    pt = [r for r in read(pt_path) if r["frase"].strip()]  # PT test ends with 2 blank rows
    assert len(en) == len(pt), (len(en), len(pt))
    names = {}
    rows = []
    for i, (e, p) in enumerate(zip(en, pt)):
        assert names.setdefault(e["category"], p["rotulo"]) == p["rotulo"], i
        rows.append(
            {
                "source_row": i,
                "text_en": " ".join(e["text"].split()),
                "text_pt": " ".join(p["frase"].split()),
                "intent": e["category"],
                "intent_pt": p["rotulo"],
            }
        )
    return rows


def save(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)


def main(en_train, en_test, pt_train, pt_test, out):
    train, test = load(en_train, pt_train), load(en_test, pt_test)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    langs = ("text_en", "text_pt")
    test_keys = {k: {norm(r[k]) for r in test} for k in langs}
    seen = {k: set() for k in langs}
    pool, dropped = collections.defaultdict(list), collections.Counter()
    for r in train:
        if r["intent"] not in INTENTS:
            continue
        if any(norm(r[k]) in test_keys[k] for k in langs):
            dropped["also in test"] += 1
        elif any(norm(r[k]) in seen[k] for k in langs):
            dropped["duplicate in train"] += 1
        else:
            for k in langs:
                seen[k].add(norm(r[k]))
            pool[r["intent"]].append(r)
    rng = random.Random(SEED)
    splits = {"evolution": [], "validation": [], "reserve": []}
    for intent in INTENTS:
        rng.shuffle(pool[intent])
        splits["evolution"] += pool[intent][:PER_INTENT]
        splits["validation"] += pool[intent][PER_INTENT:2 * PER_INTENT]
        splits["reserve"] += pool[intent][2 * PER_INTENT:]
    # One Portuguese test text is just "???"; drop it from both languages.
    splits["test"] = [r for r in test if r["intent"] in INTENTS and norm(r["text_pt"])]
    for name, rows in splits.items():
        save(out / f"{name}.csv", rows)
        print(name, len(rows))
    print(dict(dropped))


if __name__ == "__main__":
    main(*sys.argv[1:])
