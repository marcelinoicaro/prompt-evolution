# Public Results Archive

This directory contains sanitized, reproducible result summaries exported from local `runs/` logs (which remain gitignored). No GCP project IDs, billing IDs, or personal paths are stored here.

- `summary.json`: Complete metrics, token counts, validation trajectories, winning prompts, diagnoses, and paired statistical comparisons across Arms A (Baseline), B (Blind GA), C (Reflective GA), D (One-Shot Reflection), Cross-Language Transfer, Length Ablation, and the 5× Scale Stress Test.
- `test_predictions.json`: Per-example predictions on the 479-row official `test.csv` for every evaluated prompt, allowing independent verification of all accuracies, macro F1s, exact McNemar p-values, and paired bootstrap confidence intervals.

To regenerate all figures in `docs/figures/` directly from these files (zero cloud calls):

```bash
uv sync --extra charts
uv run python scripts/generate_charts.py
```
