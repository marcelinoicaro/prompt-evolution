# Phase 2 Experiments: Stress-Testing One-Shot Reflection (Pre-Registered Protocol)

[Português do Brasil](experiments-v2.pt-BR.md)

This document pre-registers all five follow-up experiments designed to test the limits, stability, and production readiness of one-shot reflection (Arm D). All hypotheses, controls, and evaluation criteria are locked here **before** running any evaluation on `test.csv`.

## Protocol Rules

1. Every prompt is generated using **only** `evolution.csv` (or `data/draft/evolution.csv` in Experiment 2.4).
2. Any model/prompt selection uses **only** `validation.csv`.
3. `test.csv` (479 rows) is evaluated **once** per experiment wave after all prompts are frozen.
4. Every run logs full token counts, estimated USD cost, prompt length, per-class F1, and per-example predictions for paired statistical tests.

> **Execution note (2027-01-01):** Rule 3 changed during the 2026-12-30 run. To make long runs resumable after interruptions, `scripts/run_v2.py` evaluated each prompt on `test.csv` right after it was generated and checkpointed the result to disk. No test result was ever used to create or select any prompt. Note also that these 479 rows are the same `test.csv` used in Phase 1, and this protocol entered GitHub in the same commit as the results.

## Sub-Experiments

### 2.1 Variance Decomposition & Best-of-K Validation (`variance`)
- **Question:** Where does Arm D's seed-to-seed variance come from—*which 8 mistakes you pick*, or *stochasticity in the LLM rewrite*? And does picking the best of `K` reflections on `validation.csv` improve test accuracy?
- **Design (EN, 2 × N runs; locked at N = 10):**
  - **Factor A (Rewrite stochasticity):** Hold the exact same 8 baseline errors fixed (`seed=42`, fold 0) and generate `N` independent rewrites at `temperature=0.5` (plus 1 deterministic `temperature=0.0` reference).
  - **Factor B (Error-sample sensitivity):** Hold the optimizer deterministic (`temperature=0.0`) and draw `N` different 8-error subsets from Baseline A's full error pool on `evolution.csv` (120 rows).
  - **Offline Best-of-K check:** Resample subsets of size `K ∈ {1, 3, 5}` from the generated candidates, select the highest `validation.csv` scorer, and measure expected `test.csv` accuracy vs. a random single reflection.

### 2.2 Self-Reflection vs. Stronger Optimizer (`self-reflect`)
- **Question:** Does the reflection gain hold when the classifier (`gemini-3.8-flash`) rewrites its own prompt instead of delegating to `gemini-helium`?
- **Design (EN & PT-BR, 3 seeds `42, 43, 44`):** Run Arm D with `optimizer_model = gemini-3.8-flash` on the exact same fold-0 error subsets used by Arm D (`gemini-helium`), comparing test accuracy, macro F1, and prompt length with paired McNemar tests.

### 2.3 Cross-Model Portability (`model-swap`)
- **Question:** Do prompts reflected for `gemini-3.8-flash` transfer unchanged to another classifier model, or are they tuned to Flash's quirks?
- **Design (EN & PT-BR, 3 seeds):** Evaluate Baseline A and the existing Arm D prompts (`seeds 42, 43, 44`) unchanged on an alternate Vertex AI classifier (default: `gemini-helium` with `thinking_level=MINIMAL`, plus optional `--alt-model` override) on `test.csv`, comparing `Arm D − Baseline` on the alternate model against the gain originally measured on Flash.

### 2.4 Clean Labels vs. Unreviewed Labels (`dirty-labels`)
- **Question:** How much of Arm D's gain comes from reflecting on **cleaned** labels (`data/evolution.csv`) versus unreviewed Banking77 labels (`data/draft/evolution.csv`, before the 47 swaps)?
- **Design (EN & PT-BR, 3 seeds `42, 43, 44`):** Run Arm D using errors from `data/draft/evolution.csv` (same stratified fold-0 sampling) and compare on `test.csv` against clean Arm D and Baseline A, breaking down error clusters on the intent pairs most affected by `data/decisions.csv`.

### 2.5 Production Abstention & Calibration (`abstention`)
- **Question:** Beyond forced 1-of-12 accuracy, how do Baseline A and Arm D compare when allowed to abstain / escalate ambiguous tickets with a runner-up intent?
- **Design (EN & PT-BR, Baseline A + 3 Arm D seeds):** Use a structured calibrated schema (`intent`, `runner_up`, `confidence ∈ {high, medium, low}`, `should_escalate`). Report:
  - Selective accuracy on auto-routed tickets and coverage (% auto-routed)
  - Top-2 recall across all tickets and among escalated tickets
  - Expected operational cost per ticket under wrong-route penalty multipliers `c_err ∈ {3, 5}` (where escalation costs `1.0` and correct auto-routing costs `0.0`).
