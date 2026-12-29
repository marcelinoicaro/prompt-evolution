# prompt-evolution

[Português do Brasil](README.pt-BR.md)

A genetic algorithm that optimizes Gemini prompts. This repository goes with the article on natural selection of prompts, planned for March 2, 2027.

**Main question:** at roughly equal cost, what improves a prompt more: evolving blindly, evolving by learning from mistakes—or does a single no-evolution reflection already capture the gain?

## Goals

1. Show how a genetic algorithm can optimize a prompt, with the LLM acting as the genetic operators.
2. Compare blind evolution (EvoPrompt style) with reflective mutation (GEPA style) at equal cost.
3. Do it in two languages, English and Brazilian Portuguese, on the same examples.

Suggested positioning: a teaching example that is ready to run on Google Cloud and is measured against a hand-written prompt. It is not a new technique.

## Status

| Item | Status |
|---|---|
| Method: EvoPrompt genetic algorithm as the base, plus GEPA-style reflection | Approved |
| Dataset: Banking77, English and Brazilian Portuguese, 12 intents | Approved |
| Evolution, validation and test sets | Ready |
| Individual, operators, fitness and cost controls | Suggested, see [docs/experiments.md](docs/experiments.md) |
| Gemini models and access | `gemini-3.8-flash` (classification) and `gemini-helium` (rewriting/reflection), via the `google-genai` SDK on Vertex AI with ADC (no API keys) — Approved |
| Infrastructure and initial budget | Minimal Terraform in [infra/terraform/](infra/terraform/README.md) and $40 USD initial cap — Approved |
| Baseline prompt (Arm A) | Completed — 74.95% EN / 73.90% PT-BR on `test.csv` |
| Experiments 1–5 + Arm D (1-shot reflection, no GA) | Completed in $59.48 / $60.00 USD — see [docs/results.md](docs/results.md) and [results/](results/README.md) |
| Evolution code (Arms A, B, C and D) | Complete in `src/prompt_evolution/` and `scripts/` |

Official `test.csv` summary (479 examples, 3-seed mean): **Reflective GA (77.31% EN / 78.91% PT-BR)** and **Arm D — single reflection without evolution (77.87% EN / 78.85% PT-BR, 23×–30× fewer optimization tokens and 20×–27× lower cost, excluding validation)** both beat **Blind GA (75.23% EN / 74.53% PT-BR)** and the **hand-written Baseline (74.95% EN / 73.90% PT-BR)**.

## What is here

- [docs/results.md](docs/results.md): full results across Arms A–D, 5× stress test, and paired statistics.
- [results/](results/README.md): sanitized public results archive (`summary.json` and `test_predictions.json`) to re-verify every metric and chart offline.
- [docs/experiments.md](docs/experiments.md): the experiments and the evaluation protocol.
- [data/README.md](data/README.md): the datasets, how they were built and their known problems.
- `data/`: the final sets, the original files and the review log.
- `src/prompt_evolution/`: Vertex AI client, local budget cap, genetic operators, evolution engine, and metrics.
- `scripts/`: scripts to rebuild datasets (pure Python 3), run experiments, and generate charts from `results/`.
- `tests/`: offline unit tests (zero cloud calls).
- `infra/terraform/`: minimal Google Cloud setup (Vertex AI API, least-privilege service account without static keys, and optional billing budget alert).

## Security

- **No API keys or static service account JSON keys:** the project uses the `google-genai` SDK on Vertex AI with Application Default Credentials (ADC) or keyless service account impersonation.
- **No secrets or personal IDs in Git:** `.env`, `terraform.tfvars`, and `*.tfstate*` are gitignored. Copy the `.example` templates locally.
- **Two-layer budget protection:** GCP Billing Budget alert (Terraform) plus a local hard spending cap enforced in Python before calls exceed the budget.

## Reproducing and next steps

- **Re-verify statistics and regenerate figures offline ($0 cloud cost):** `uv sync --extra charts && uv run python scripts/generate_charts.py` from [results/summary.json](results/summary.json) and [results/test_predictions.json](results/test_predictions.json).
- **Run on your own GCP project:** follow [infra/terraform/README.md](infra/terraform/README.md), copy `.env.example` to `.env`, and run the scripts in `scripts/`.
- **Planned follow-up study:** testing reflection and evolution on a privacy task (PUPA).

## References

- [EvoPrompt](https://arxiv.org/abs/2309.08532)
- [GEPA paper](https://arxiv.org/abs/2507.19457) and [code](https://github.com/gepa-ai/gepa)
- [Promptbreeder](https://arxiv.org/abs/2309.16797)
- [Banking77](https://arxiv.org/abs/2003.04807)
