# Results

[Português do Brasil](results.pt-BR.md)

All metrics, winning prompts, and example-by-example predictions are archived in sanitized public form under [results/](../results/README.md) (`summary.json` and `test_predictions.json`), so every accuracy, McNemar p-value, and paired bootstrap CI can be independently verified without cloud calls.

- **Models:** `gemini-3.8-flash` (`temperature=0.0`, `thinking_level=LOW`) for classification; `gemini-helium` for genetic operators and reflection, via the `google-genai` SDK on Vertex AI with ADC (no API keys).
- **1× Evolution setup (Option 1):** population `8`, elitism `2`, stratified `60`-example minibatch (5/intent across 2 folds of `evolution.csv`), length penalty `0.025` per 1,000 chars, target fair cap of `750k` tokens per run (counting classification and optimizer calls during evolution; **excluding** validation and test evaluations).
- **Approximate cost parity note:** because each run finishes its final generation batch before stopping, Arm C averaged **+3.3% more fair tokens** than Arm B (`796k` vs. `771k`, reaching `892k` on PT `seed=44` vs. `827k`).
- **Test-set protocol disclosure:** Experiments 1–4 evaluated `test.csv` once at the end of the 1× suite. Experiment 5 (5× scale) and Arm D (one-shot reflection) were designed and run **after** those initial test results were known—though all prompts were selected/generated using only `evolution.csv` and `validation.csv`.
- **Total project spend (Experiments 1–4: $37.03 + 5× Scale: $17.26 + Arm D: $5.19):** **$59.48 / $60.00 USD** (conservative standard pricing).

---

## 1. Main Comparison: A (Baseline), B (Blind GA), C (Reflective GA), and D (1-Shot Reflection)

### Official Evaluation on `test.csv` (479 examples)

#### English (EN)
| Arm / Seed | Test Accuracy | 95% CI (Wilson) | Macro F1 | Length | Validation | Fair Tokens (evo) |
|---|---:|---|---:|---:|---:|---:|
| **A. Baseline** (manual) | **74.95%** | `[70.9%, 78.6%]` | 0.7470 | 862c | 87.50% | — |
| B. Blind GA (`s42`) | 75.37% | `[71.3%, 79.0%]` | 0.7520 | 678c | 86.67% | 758k |
| B. Blind GA (`s43`) | 75.99% | `[72.0%, 79.6%]` | 0.7584 | 1,202c | 86.67% | 750k |
| B. Blind GA (`s44`) | 74.32% | `[70.2%, 78.0%]` | 0.7395 | 639c | 88.33% | 768k |
| **B. Mean (3 seeds)** | **75.23%** | — | **0.7500** | **840c** | **87.22%** | **759k** |
| C. Reflective GA (`s42`) | 77.45% | `[73.5%, 81.0%]` | 0.7729 | 1,723c | 92.50% | 760k |
| C. Reflective GA (`s43`) | 78.08% | `[74.2%, 81.6%]` | 0.7790 | 1,690c | 89.17% | 771k |
| C. Reflective GA (`s44`) | 76.41% | `[72.4%, 80.0%]` | 0.7639 | 1,631c | 90.83% | 797k |
| **C. Mean (3 seeds)** | **77.31%** | — | **0.7719** | **1,681c** | **90.83%** | **776k** |
| D. 1-shot reflection, no GA (`s42`) | 77.66% | `[73.7%, 81.2%]` | 0.7760 | 1,466c | 88.33% | ~27k |
| D. 1-shot reflection, no GA (`s43`) | **80.38%** | `[76.6%, 83.7%]` | **0.8032** | 1,392c | 90.00% | ~27k |
| D. 1-shot reflection, no GA (`s44`) | 75.57% | `[71.5%, 79.2%]` | 0.7535 | 1,681c | 90.00% | ~27k |
| **D. Mean (3 seeds)** | **77.87%** | — | **0.7776** | **1,513c** | **89.44%** | **~27k** |

Paired comparisons on `test.csv` (EN — pooled bootstrap CIs apply to these fixed prompts across the 479 test items, not to new training runs):
- **C vs. B:** mean **+2.09 pp**, 95% CI **`[+0.42, +3.83]`** (per seed: `p = 0.0755`, `0.1641`, `0.1102` — no single seed significant alone).
- **C vs. A:** mean **+2.37 pp**, 95% CI **`[+0.35, +4.45]`** (per seed: `p = 0.0428`, `0.0400`, `0.2649`).
- **D vs. A:** mean **+2.92 pp**, 95% CI **`[+0.77, +5.22]`** (per seed: `p = 0.0919`, `0.0003`, `0.7283`).
- **C vs. D (evolution vs. 1-shot reflection):** mean **−0.56 pp**, 95% CI **`[−2.02, +0.77]`** — **tied on average**. In EN, Arm D prompts were **10% shorter** than Arm C (`1,513c` vs. `1,681c`); Arm C's narrower range (`1.7 pp` vs. `4.8 pp`) is based on only 3 seeds and is not statistically significant (`p ≈ 0.22`, approximate two-sided F-test).

#### Brazilian Portuguese (PT-BR)
| Arm / Seed | Test Accuracy | 95% CI (Wilson) | Macro F1 | Length | Validation | Fair Tokens (evo) |
|---|---:|---|---:|---:|---:|---:|
| **A. Baseline** (manual) | **73.90%** | `[69.8%, 77.6%]` | 0.7365 | 1,002c | 86.67% | — |
| B. Blind GA (`s42`) | 73.90% | `[69.8%, 77.6%]` | 0.7365 | 1,002c | 86.67% | 761k |
| B. Blind GA (`s43`) | 74.95% | `[70.9%, 78.6%]` | 0.7472 | 884c | 89.17% | 763k |
| B. Blind GA (`s44`) | 74.74% | `[70.7%, 78.4%]` | 0.7448 | 910c | 88.33% | 827k |
| **B. Mean (3 seeds)** | **74.53%** | — | **0.7428** | **932c** | **88.06%** | **784k** |
| C. Reflective GA (`s42`) | 78.91% | `[75.0%, 82.3%]` | 0.7883 | 1,602c | 90.83% | 787k |
| C. Reflective GA (`s43`) | 78.91% | `[75.0%, 82.3%]` | 0.7890 | 1,907c | 90.00% | 772k |
| C. Reflective GA (`s44`) | 78.91% | `[75.0%, 82.3%]` | 0.7883 | 1,423c | 90.83% | 892k |
| **C. Mean (3 seeds)** | **78.91%** | — | **0.7885** | **1,644c** | **90.55%** | **817k** |
| D. 1-shot reflection, no GA (`s42`) | **79.96%** | `[76.1%, 83.3%]` | **0.7993** | 1,974c | 88.33% | ~33k |
| D. 1-shot reflection, no GA (`s43`) | 78.50% | `[74.6%, 81.9%]` | 0.7850 | 2,343c | 90.83% | ~33k |
| D. 1-shot reflection, no GA (`s44`) | 78.08% | `[74.2%, 81.6%]` | 0.7794 | 1,994c | 90.83% | ~33k |
| **D. Mean (3 seeds)** | **78.85%** | — | **0.7879** | **2,104c** | **90.00%** | **~33k** |

Paired comparisons on `test.csv` (PT-BR — pooled CIs apply to these fixed prompts):
- **C vs. B:** mean **+4.38 pp**, 95% CI **`[+2.64, +6.26]`** (`p = 0.0001`, `0.0026`, `0.0005`).
- **C vs. A:** mean **+5.01 pp**, 95% CI **`[+2.99, +7.17]`** (`p <= 0.0001` across all 3 seeds).
- **D vs. A:** mean **+4.94 pp**, 95% CI **`[+2.78, +7.17]`** (`p < 0.0001`, `0.0038`, `0.0003`).
- **D vs. B:** mean **+4.31 pp**, 95% CI **`[+2.37, +6.33]`** (`p < 0.0001`, `0.0270`, `0.0070`).
- **C vs. D (evolution vs. 1-shot reflection):** mean **+0.07 pp**, 95% CI **`[−1.39, +1.53]`** — **essentially tied on average**. In PT-BR, Arm C produced shorter prompts (`1,644c` vs. `2,104c`), but the three identical `78.91%` scores are a coincidence: those three prompts disagree with each other on **26 to 32 examples** of `test.csv`.
- **Optimization cost ratio C / D (excluding validation):** seed by seed, Arm D used **23×–30× fewer tokens** and cost **20×–27× less**.

---

## 2. Experiment 3: Cross-Language Transfer

| Direction | Validation (3-seed mean) | Native validation | Test (`test.csv`, `seed=42`) | Macro F1 (`test.csv`) |
|---|---:|---:|---:|---:|
| **EN → PT** | **91.39%** | 90.55% (`+0.84 pp`) | **78.91%** (`[75.0%, 82.3%]`) | 0.7879 |
| **PT → EN** | **92.50%** | 90.83% (`+1.67 pp`) | **79.33%** (`[75.5%, 82.7%]`) | **0.7945** |

---

## 3. Experiment 4: Length-Penalty Ablation (`seed=42`)

This ablation changed **two variables simultaneously** (set `length_penalty = 0.0` AND removed the `<= 1,500 chars` conciseness hint in the operators) and used **+20% to +26% more fair tokens** (`956k` vs. `760k` in EN; `943k` vs. `787k` in PT). The validation accuracy differences correspond to just **1 example** in EN and **3 examples** in PT (out of 120):

| Language | With penalty + conciseness hint | Without either | Delta accuracy (val) | Delta length | Fair tokens |
|---|---|---|---|---|---|
| **EN** | **92.50%** (111/120, `1,723c`) | 91.67% (110/120, `2,605c`) | −0.83 pp (−1 ex.) | +882c (+51%) | 956k (+25.8%) |
| **PT-BR** | 90.83% (109/120, `1,602c`) | **93.33%** (112/120, `3,034c`) | +2.50 pp (+3 ex.) | +1,432c (+89%) | 943k (+19.9%) |

---

## 4. Experiment 5 (Exploratory, 1 Seed, 1 Language): 5× Scale (EN, `seed=42`, `pop=12`)

Run after the 1× test results to check whether 5× more tokens (`3.75M`) and a larger population (`12`) let Blind evolution catch up to Reflective evolution:

| Arm / Scale (EN, `seed=42`) | Fair tokens | Generations | Validation | Test (`test.csv`, 479) | Macro F1 (`test`) | Length |
|---|---:|---:|---:|---:|---:|---:|
| A. Baseline | — | 0 | 87.50% | 74.95% | 0.7470 | 862c |
| B. Blind GA (`1×`, `pop=8`) | 758k | 3 | 86.67% | 75.37% | 0.7520 | 678c |
| C. Reflective GA (`1×`, `pop=8`) | 760k | 2 | 92.50% | 77.45% | 0.7729 | 1,723c |
| **B. Blind GA (`5×`, `pop=12`)** | 3.80M | 11 | **85.83%** | **74.74%** (`[70.7%, 78.4%]`) | 0.7459 | 729c |
| **C. Reflective GA (`5×`, `pop=12`)** | 3.81M | 8 | **95.83%** | **79.33%** (`[75.5%, 82.7%]`) | **0.7922** | 1,781c |

- **C 5× vs. B 5× on `test.csv`:** **+4.59 pp** (`33` vs. `11` discordant, 95% CI `[+1.88%, +7.31%]`, McNemar **`p = 0.0013`**).
- **C 5× vs. C 1× on `test.csv`:** **+1.88 pp** (`16` vs. `7` discordant, McNemar `p = 0.0931` — suggestive, not significant at `α = 0.05`).

---

## 5. Practical Ceiling Indicators on `test.csv`

- **67 of 479 English test examples (14.0%)** were missed by **all 12 English prompts** (Baseline + 3×B + 3×C + 3×D + B 5× + C 5×; `73/479` excluding Arm D). In Portuguese, **73 of 479 (15.2%)** were missed by all **10 prompts** (Baseline + 3×B + 3×C + 3×D; `84/479` excluding Arm D). This suggests a practical ceiling for this model/task without proving how much stems from label noise versus genuine ambiguity.
- The `declined_transfer → declined_card_payment` confusion barely changed: `11` in EN baseline, `11/11/10` across C 1× seeds 42/43/44, and `11` in C 5× (`10` in PT baseline, `10/10/11` in C 1×)—accounting for ~2.3 pp of the test set.
