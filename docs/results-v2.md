# Phase 2 Results: Stress-Testing One-Shot Reflection

[Português do Brasil](results-v2.pt-BR.md)

All metrics, prompts, and example-by-example predictions from Phase 2 are archived in sanitized public form under [results/](../results/README.md) (`summary_v2.json` and `test_predictions_v2.json`), allowing independent verification of every table, exact McNemar p-value, pooled bootstrap CI, and routing cost without cloud calls.

- **Protocol & test-set disclosure:** [docs/experiments-v2.md](experiments-v2.md) was written before running Phase 2 tests (locked at `N = 10` per factor for Experiment 2.1). In the automated runner (`scripts/run_v2.py`), each prompt was evaluated on `test.csv` right after generation for crash-proof checkpointing; **no test result was used to create or select any prompt**. Note also that these 479 test rows are the same `test.csv` used in Phase 1, and the protocol and results entered GitHub together in the same commit.
- **Models:** default classifier `gemini-3.8-flash` (`temperature=0.0`, `thinking_level=LOW`); default optimizer `gemini-helium`; self-reflection optimizer `gemini-3.8-flash` (Exp 2.2); alternate classifier `gemini-helium` (`thinking_level=MINIMAL`, Exp 2.3), via the `google-genai` SDK on Vertex AI with ADC (no API keys).
- **Phase 1 baselines on `test.csv` (479 examples):** Baseline A = **74.95%** EN / **73.90%** PT-BR; Clean Arm D (`gemini-helium` optimizer) = **77.87%** EN (`77.66% / 80.38% / 75.57%`) / **78.85%** PT-BR (`79.96% / 78.50% / 78.08%`).
- **Spend:** Phase 2 spent **$40.30 USD** (cumulative project total: **$99.78 / $100.00 USD** across Phase 1 + Phase 2 under conservative standard pricing).

---

## 1. Experiment 2.1: Variance Decomposition & Best-of-K Validation (EN, `N = 10`)

Baseline A made `16` errors across the 120 rows of `evolution.csv` (EN). We separated Arm D's variance into two factors:
- **Factor A (Rewrite stochasticity):** fixed the exact same 8 baseline errors (`seed=42`, fold 0) and generated `10` independent rewrites at `temperature=0.5` (plus 1 deterministic `temperature=0.0` reference: `78.50%` test, `90.83%` val, `1,934c`).
- **Factor B (Error-sample sensitivity):** fixed the optimizer at `temperature=0.0` and drew `10` different 8-error subsets from the full 16-error pool on `evolution.csv`.

| Factor (`N = 10`, EN) | Mean `test.csv` | SD (`test.csv`) | Range (`test.csv`) | Mean length |
|---|---:|---:|---|---:|
| **Factor A** (fixed 8 errors, `temp=0.5`) | **79.96%** | **0.93 pp** | `78.50%–81.63%` | 1,687c |
| **Factor B** (resampled 8 errors, `temp=0.0`) | **78.89%** | **1.46 pp** | `76.62%–80.79%` | 1,598c |

- **Variance attribution:** *which 8 errors you show the model* appeared more variable (`1.46² / 0.93² = 2.49×` sample variance ratio), but with only `N = 10` runs per factor a difference of that size is **not statistically significant** (`p ≈ 0.19`, two-sided F-test).

### Offline Best-of-K Selection on `validation.csv` (2,000 resamples)

| Candidate Pool | `K = 1` (val → test ± SD) | `K = 3` (val → test ± SD) | `K = 5` (val → test ± SD) |
|---|---|---|---|
| **Factor A** (fixed 8 errors, 10 runs) | `90.50%` → **79.97%** (`±0.90`) | `92.42%` → **80.55%** (`±0.81`) | `93.31%` → **80.75%** (`±0.63`) |
| **Factor B** (different 8-error subsets, 10 runs) | `89.74%` → **78.89%** (`±1.38`) | `90.22%` → **78.78%** (`±1.63`) | `90.41%` → **78.20%** (`±1.60`) |
| **Combined** (all 20 candidates) | `90.11%` → **79.43%** (`±1.24`) | `91.45%` → **79.89%** (`±1.44`) | `92.11%` → **80.15%** (`±1.33`) |

- Picking the best of `K = 3–5` rewrites on a **fixed** error sample modestly improved test accuracy (`+0.78 pp`) and narrowed SD (`0.90 → 0.63 pp`).
- Across **different** error samples (Factor B), selecting on 120 validation rows dropped expected test accuracy (`78.89% → 78.20%`)—though that drop depended on a single outlier (`resamp8_t0_r5`: `90.83%` val, `76.62%` test). Excluding that one prompt and averaging across all 126 exact combinations (using the `(val_acc, -prompt_chars)` tie-breaker), Best-of-5 modestly improved Factor B (`79.15% → 79.71%`). This illustrates a concrete risk when ranking candidates on a small 120-row validation set.
- **Validation winner stability (bootstrap over the 120 validation rows, reproducible from `results/val_predictions_v2.json`):** in Factor A, validation scores spread across an 8-message range (`105/120` to `113/120`, `87.50%–94.17%`), and across 100 fixed 5-candidate draws (500 validation bootstraps each) the original validation winner stayed #1 **72.4%** of the time (across all 10 candidates, just two prompts—`r9` at `52.7%` and `r1` at `38.9%`—accounted for `91.6%` of wins). In Factor B, all 10 prompts sat inside a 2-message band (`107/120` to `109/120`, `89.17%–90.83%`): the original winner of a fixed 5-candidate draw stayed #1 only **36.0%** of the time, and on average **4.27 of the 5 candidates** won at least 5% of resamples (across all 10, the top prompt won only `22.9%` of resamples and 7 of 10 reached `>= 5%`).

---

## 2. Experiment 2.2: Self-Reflection (`gemini-3.8-flash` Optimizer vs. `gemini-helium`)

Arm D was rerun on the exact same fold-0 error subsets (`seeds 42, 43, 44`), replacing the `gemini-helium` optimizer with `gemini-3.8-flash` itself.

#### English (EN)
| Seed | Validation | Test Accuracy | 95% CI (Wilson) | Macro F1 | Length | vs. Baseline A (`p`) | vs. Helium Arm D (`p`) |
|---|---:|---:|---|---:|---:|---:|---:|
| `s42` | 91.67% | 79.96% | `[76.1%, 83.3%]` | 0.7988 | 1,699c | `+5.01 pp` (`0.0005`) | `+2.30 pp` (`0.0801`) |
| `s43` | 93.33% | **82.88%** | `[79.3%, 86.0%]` | **0.8283** | 1,845c | `+7.93 pp` (`<0.0001`) | `+2.51 pp` (`0.0227`) |
| `s44` | 92.50% | 77.45% | `[73.5%, 81.0%]` | 0.7729 | 1,693c | `+2.51 pp` (`0.0169`) | `+1.88 pp` (`0.0931`) |
| **Mean (3 seeds)** | **92.50%** | **80.10%** | — | **0.8000** | **1,746c** | **+5.15 pp** `[+3.06, +7.38]` | **+2.23 pp** `[+0.97, +3.55]` |

#### Brazilian Portuguese (PT-BR)
| Seed | Validation | Test Accuracy | 95% CI (Wilson) | Macro F1 | Length | vs. Baseline A (`p`) | vs. Helium Arm D (`p`) |
|---|---:|---:|---|---:|---:|---:|---:|
| `s42` | 90.00% | 79.33% | `[75.5%, 82.7%]` | 0.7930 | 1,766c | `+5.43 pp` (`0.0002`) | `−0.63 pp` (`0.6776`) |
| `s43` | 92.50% | **79.54%** | `[75.7%, 82.9%]` | **0.7950** | 1,684c | `+5.64 pp` (`0.0003`) | `+1.04 pp` (`0.3833`) |
| `s44` | 91.67% | 76.83% | `[72.8%, 80.4%]` | 0.7687 | 1,970c | `+2.92 pp` (`0.0288`) | `−1.25 pp` (`0.3616`) |
| **Mean (3 seeds)** | **91.39%** | **78.57%** | — | **0.7856** | **1,807c** | **+4.66 pp** `[+2.23, +7.10]` | **−0.28 pp** `[−1.60, +1.04]` |

- **Takeaway:** You do **not** need a separate stronger optimizer model—`gemini-3.8-flash` reflecting on its own mistakes **worked just as well as** `gemini-helium`. Note an important caveat on the apparent EN advantage (`+2.23 pp`, pooled fixed-prompt CI `[+0.97, +3.55]`): on `s42`, Flash scored `79.96%` vs. Helium's original `77.66%`, but when Helium generated 10 new rewrites on those exact same 8 errors in Exp 2.1 (Factor A), its mean was also **`79.96%`**. Because the pooled test-item CI does not include rewrite-to-rewrite variance, the EN gap on `s42` likely reflects an unlucky original Helium rewrite rather than Flash systematically beating Helium.

---

## 3. Experiment 2.3: Cross-Model Portability (Model Swap to `gemini-helium`)

Baseline A and the Phase 1 Arm D prompts (originally reflected for `gemini-3.8-flash`) were evaluated **unchanged** on `gemini-helium` (`temperature=0.0`, `thinking_level=MINIMAL`) over `test.csv`.

| Language | Prompt | Test Accuracy (`gemini-helium`) | 95% CI (Wilson) | Macro F1 | Delta vs. Helium Base (`p`) | Original Flash Lift |
|---|---|---:|---|---:|---:|---:|
| **EN** | Baseline A | **78.91%** | `[75.0%, 82.3%]` | 0.7859 | — | — |
| EN | Arm D (`s42`) | 82.25% | `[78.6%, 85.4%]` | 0.8214 | `+3.34 pp` (`0.0139`) | `+2.71 pp` |
| EN | Arm D (`s43`) | 82.25% | `[78.6%, 85.4%]` | 0.8220 | `+3.34 pp` (`0.0113`) | `+5.43 pp` |
| EN | Arm D (`s44`) | 80.79% | `[77.0%, 84.1%]` | 0.8080 | `+1.88 pp` (`0.0784`) | `+0.63 pp` |
| **EN** | **Arm D Mean** | **81.76%** | — | **0.8171** | **+2.85 pp** `[+0.97, +4.80]` | **+2.92 pp** |
| **PT-BR** | Baseline A | **75.57%** | `[71.5%, 79.2%]` | 0.7514 | — | — |
| PT-BR | Arm D (`s42`) | 80.38% | `[76.6%, 83.7%]` | 0.8026 | `+4.80 pp` (`0.0002`) | `+6.05 pp` |
| PT-BR | Arm D (`s43`) | 80.58% | `[76.8%, 83.9%]` | 0.8053 | `+5.01 pp` (`0.0001`) | `+4.59 pp` |
| PT-BR | Arm D (`s44`) | 79.75% | `[75.9%, 83.1%]` | 0.7939 | `+4.18 pp` (`0.0017`) | `+4.18 pp` |
| **PT-BR** | **Arm D Mean** | **80.24%** | — | **0.8006** | **+4.66 pp** `[+2.64, +6.82]` | **+4.94 pp** |

- **Takeaway & caveat:** Almost the entire one-shot reflection lift held unchanged on `gemini-helium` (`+2.85 pp` vs. `+2.92 pp` in EN; `+4.66 pp` vs. `+4.94 pp` in PT-BR). **Important caveat:** `gemini-helium` was the optimizer that **wrote** these Arm D prompts in Phase 1, so this confirms the gain holds on the writer model, not yet on a third model unrelated to the optimization process.

---

## 4. Experiment 2.4: Clean Labels vs. Unreviewed Labels (`data/draft/evolution.csv`)

Arm D was rerun using errors against the **unreviewed** `data/draft/evolution.csv` (before replacing **21** questionable evolution rows—the other **26** of the 47 swaps in `data/decisions.csv` were in `validation.csv`), and evaluated on the untouched official `test.csv`.

#### English (EN)
| Seed | Draft Fold-0 Errors (Swapped in 8-Sample) | Validation (clean) | Test Accuracy | 95% CI (Wilson) | Macro F1 | Dirty vs. Base (`p`) | Clean D − Dirty D (`p`) |
|---|---:|---:|---:|---|---:|---:|---:|
| `s42` | 16 (`2/8`) | 86.67% | 75.16% | `[71.1%, 78.8%]` | 0.7493 | `+0.21 pp` (`1.0000`) | `+2.51 pp` (`0.1189`) |
| `s43` | 14 (`3/8`) | 83.33% | 73.70% | `[69.6%, 77.4%]` | 0.7369 | `−1.25 pp` (`0.4709`) | `+6.68 pp` (`0.0001`) |
| `s44` | 13 (`2/8`) | 85.83% | 75.57% | `[71.5%, 79.2%]` | 0.7534 | `+0.63 pp` (`0.7111`) | `0.00 pp` (`1.0000`) |
| **Mean** | — | **85.28%** | **74.81%** | — | **0.7465** | **−0.14 pp** `[−2.23, +1.95]` | **+3.06 pp** `[+1.32, +4.87]` |

#### Brazilian Portuguese (PT-BR)
| Seed | Draft Fold-0 Errors (Swapped in 8-Sample) | Validation (clean) | Test Accuracy | 95% CI (Wilson) | Macro F1 | Dirty vs. Base (`p`) | Clean D − Dirty D (`p`) |
|---|---:|---:|---:|---|---:|---:|---:|
| `s42` | 16 (`2/8`) | 90.00% | 78.08% | `[74.2%, 81.6%]` | 0.7784 | `+4.18 pp` (`0.0008`) | `+1.88 pp` (`0.1078`) |
| `s43` | 15 (`4/8`) | 85.83% | 73.49% | `[69.4%, 77.2%]` | 0.7377 | `−0.42 pp` (`0.8974`) | `+5.01 pp` (`0.0015`) |
| `s44` | 17 (`3/8`) | 85.00% | 76.41% | `[72.4%, 80.0%]` | 0.7623 | `+2.51 pp` (`0.0730`) | `+1.67 pp` (`0.2430`) |
| **Mean** | — | **86.94%** | **75.99%** | — | **0.7595** | **+2.09 pp** `[−0.07, +4.24]` | **+2.85 pp** `[+1.46, +4.31]` |

- **Few swapped rows in the sample & comparison to clean runs:** Only **21** of the 47 swaps were in `evolution.csv`, and only **2 to 4 of the 8 errors** shown to the optimizer per run were swapped rows (though the remaining errors in each 8-error sample also differed between the draft and clean sets). All 3 dirty English runs (`73.70%–75.57%`) scored below **all 20** new clean English reflections from Exp 2.1 (`76.62%–81.63%`); among the 3 original clean runs, `s44` tied its dirty counterpart at `75.57%`.
- **Confusion-pair pattern:** On EN `test.csv` (mean errors per seed), Dirty Arm D made more errors than Clean Arm D on `beneficiary_not_allowed → failed_transfer` (`15.7` vs. `12.0`), `reverted_card_payment? → declined_card_payment` (`11.3` vs. `7.0`), `top_up_reverted → top_up_failed` (`12.3` vs. `10.0`), and `pending_transfer → transfer_timing` (`8.7` vs. `6.3`). Note that those four intents accounted for 20 of the 47 total swaps; the most-swapped intent overall (`declined_transfer`, 11 swaps across evolution + validation) showed no extra error on `declined_transfer → declined_card_payment` (`10.7` vs. `10.7`).
- **Takeaway:** Cleaning the evolution labels did **not** hurt transfer to the untouched `test.csv`—it made reflection work in the first place. Clean reflection beat dirty reflection by **`+3.06 pp` (`[+1.32, +4.87]`) in EN** and **`+2.85 pp` (`[+1.46, +4.31]`) in PT-BR**.

---

## 5. Experiment 2.5: Production Abstention & Calibration (`test.csv`)

Baseline A and the 3 Arm D prompts were evaluated with a structured calibrated schema (`intent`, `runner_up`, `confidence ∈ {high, medium, low}`, `should_escalate`). Because the output format changed from a single forced label to structured JSON with runner-up and confidence, Baseline A's forced top-1 accuracy shifted slightly (`75.57%` EN / `75.16%` PT-BR vs. `74.95%` / `73.90%` in Phase 1). Operational routing cost sets `correct auto-route = 0`, `human escalation = 1`, and `wrong auto-route = c_err ∈ {3, 5}`.

| Language / Prompt | Forced Top-1 | All Top-2 Recall | Forced Cost (`3×` / `5×`) | `high`-Conf Coverage | `high`-Conf Selective Acc | Escalated Top-2 Recall | `high`-Conf Cost (`3×` / `5×`) | `should_escalate` Cov / Sel Acc / Cost `3×` |
|---|---:|---:|---|---:|---:|---:|---|---|
| **EN Baseline** | 75.57% | 87.68% | `0.733` / `1.221` | 73.07% | 82.29% | 75.97% | `0.658` / `0.917` | `80.79%` / `79.84%` / `0.681` |
| **EN Arm D (3-seed mean)** | **78.98%** | **89.70%** | **`0.631`** / **`1.051`** | **74.88%** | **85.95%** | **80.51%** | **`0.566`** / **`0.777`** | **`83.79%`** / **`82.53%`** / **`0.601`** |
| **PT-BR Baseline** | 75.16% | 86.22% | `0.745` / `1.242` | 77.87% | 80.43% | 73.58% | `0.679` / `0.983` | `84.97%` / `78.62%` / `0.695` |
| **PT-BR Arm D (3-seed mean)** | **79.47%** | **90.12%** | **`0.616`** / **`1.027`** | **79.40%** | **85.03%** | **79.14%** | **`0.563`** / **`0.801`** | **`87.75%`** / **`82.48%`** / **`0.584`** |

### Decomposition of Expected Routing Cost Reduction (vs. Forced Baseline)

| Setting | Escalation Only (`high`-conf) | Reflection Only (forced Arm D) | Both Combined |
|---|---:|---:|---:|
| **EN, `3×` error cost** | `−10.3%` | `−14.0%` | **`−22.7%`** |
| **PT-BR, `3×` error cost** | `−9.0%` | `−17.4%` | **`−24.5%`** |
| **EN, `5×` error cost** | `−25.0%` | `−14.0%` | **`−36.4%`** |
| **PT-BR, `5×` error cost** | `−20.8%` | `−17.4%` | **`−35.5%`** |

- **Confidence separates easier from harder cases:** on Baseline A, accuracy drops sharply across confidence tiers (`high: 82.3%`, `medium: 61.6%`, `low: 29.4%` in EN; `high: 80.4%`, `medium: 61.5%`, `low: 26.7%` in PT-BR)—though `high`-confidence baseline predictions still miss ~18–20% of tickets.
- **Reflection and escalation add up:** at `3×` error cost, reflection alone actually reduced cost *more* than escalation alone (`14%–17%` vs. `9%–10%`); at `5×` error cost, escalation weighed more (`21%–25%` vs. `14%–17%`). Combining both improved coverage and selective accuracy simultaneously, cutting expected cost by `23%–24%` (`3×`) and `36%` (`5×`), with **~79%–81%** top-2 recall on escalated tickets.
