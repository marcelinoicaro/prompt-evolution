# Datasets

[Português do Brasil](README.pt-BR.md)

Banking77 is a set of online banking questions, each labeled with one intent. These files use 12 of its 77 intents. Every row holds the same example in English and in Brazilian Portuguese.

| File | Rows | Per intent | Use |
|---|---|---|---|
| `evolution.csv` | 120 | 10 | Compute fitness |
| `validation.csv` | 120 | 10 | Choose the final prompt |
| `test.csv` | 479 | 40 (39 for `declined_transfer`) | Final score only |
| `reserve.csv` | 1,404 | 93 to 146 | Spare training rows, not reviewed |
| `intents.csv` | 12 | | Intent names in both languages |
| `decisions.csv` | 58 | | Review log: rows kept or swapped, and why (in Portuguese) |
| `draft/` | | | The sets before the review, plus the rows marked as doubtful |
| `raw/` | | | Original files, unchanged |

## Columns

- `source_row`: 0-based row in the original file (`raw/*/test.csv` for the test set, `raw/*/train.csv` for the others).
- `text_en`, `text_pt`: the message in each language.
- `intent`, `intent_pt`: the label in each language. One label really ends in a question mark: `reverted_card_payment?`.

Files are UTF-8 with commas.

## How the sets were built

1. Kept only the 12 intents. The two languages match row by row.
2. Dropped 54 training rows whose text, in either language, repeats a test text, and 53 that repeat another training text. Case and punctuation were ignored.
3. Drew 10 examples per intent for evolution and 10 for validation (seed 42).
4. Reviewed those 240 rows. 58 looked doubtful: 11 were kept because the data uses that label consistently, and 47 were swapped for clear rows of the same intent.
5. Kept the official test with its original labels. One row was dropped in both languages because its Portuguese text was only "???".

**The labels were checked by the author, with help from an AI (Claude).** Mention the AI help in anything published.

## Known problems

- **Leakage through translation.** Different English sentences can become the same Portuguese sentence. Checking English alone found 7 test texts repeated in training for these intents. Checking both languages led to 54 training rows being dropped.
- **Label errors.** [One study](https://aclanthology.org/2022.insights-1.19) estimates that up to 14% of the original training labels may be wrong. The translation did not fix them.
- **Repeats inside the test.** One text repeats in English and 12 repeat in Portuguese, always with the same label. They were kept, since this is the official test.
- **Machine translation.** The Portuguese text was translated by GPT models and then reviewed by people. Some odd sentences remain.

## Rebuild

From the repository root:

```
python scripts/build_sets.py data/raw/en/train.csv data/raw/en/test.csv data/raw/pt-BR/train.csv data/raw/pt-BR/test.csv data/draft
python scripts/apply_review.py data/draft data/decisions.csv data
```

## License and credits

Both sources use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Keep these credits if you share the data. The files outside `raw/` were changed as described above.

- English: [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets), PolyAI. Casanueva, Temcinas, Gerz, Henderson and Vulic, "Efficient Intent Detection with Dual Sentence Encoders", 2020, [arXiv:2003.04807](https://arxiv.org/abs/2003.04807).
- Portuguese: [BANKING77-PTBR](https://huggingface.co/datasets/c2d-usp/banking77-pt-br). Dimant, G.; Peres, S. M.; Almeida Filho, G. A.; Blay, E. A.; Silva, C. H. C.; Silva, C. V. M., 2025. Programa de Bolsas Itaú (PBI), Centro de Ciência de Dados POLI/USP, supported by Itaú Unibanco S.A.
