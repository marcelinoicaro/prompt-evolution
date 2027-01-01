# Public Results Archive

This directory contains sanitized, reproducible result summaries exported from local `runs/` logs (which remain gitignored). No GCP project IDs, billing IDs, or personal paths are stored here.

- `summary.json`: Phase 1 metrics, token counts, validation trajectories, winning prompts, diagnoses, and paired statistical comparisons across Arms A (Baseline), B (Blind GA), C (Reflective GA), D (One-Shot Reflection), Cross-Language Transfer, Length Ablation, and the 5× Scale Stress Test.
- `test_predictions.json`: Phase 1 per-example predictions on the 479-row official `test.csv` for every evaluated prompt, allowing independent verification of all accuracies, macro F1s, exact McNemar p-values, and paired bootstrap confidence intervals.
- `summary_v2.json`: Phase 2 metrics, variance decomposition (`N=10`), Best-of-K validation simulations, self-reflection (`gemini-3.8-flash`), cross-model portability (`gemini-helium`), dirty vs. clean label reflection, and production abstention/calibration routing costs.
- `test_predictions_v2.json`: Phase 2 per-example predictions (including calibrated `runner_up`, `confidence`, and `should_escalate` outputs for Experiment 2.5) on `test.csv`.
- `val_predictions_v2.json`: Per-example predictions on the 120-row `validation.csv` for all 20 Experiment 2.1 prompts (Factor A and Factor B), enabling offline verification of the Best-of-K validation winner stability bootstrap.

**Offline recomputation note:** all JSON files in `results/` are self-contained—you can independently recompute every accuracy, macro F1, McNemar p-value, paired bootstrap CI, routing cost, and validation-stability bootstrap directly from `summary*.json`, `test_predictions*.json`, and `val_predictions_v2.json`. The export scripts (`scripts/export_public_results*.py`) read local gitignored `runs/` and `.cache/` logs created during cloud execution, so they are only needed when regenerating this archive after a new cloud run.

To regenerate all figures in `docs/figures/` directly from these files (zero cloud calls):

```bash
uv sync --extra charts
uv run python scripts/generate_charts.py
uv run python scripts/generate_charts_v2.py
```
