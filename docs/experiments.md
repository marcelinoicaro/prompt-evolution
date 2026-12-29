# Experiments

[Português do Brasil](experiments.pt-BR.md)

Each item is marked **Approved**, **Suggested** (a proposal still open to change) or **To decide**.

## Task

Classify a bank customer's message into one of 12 intents, all around the question "where is my money?". **Approved.** The list is in `data/intents.csv`.

The intents were chosen because they are easy to confuse. In English, a simple classifier (TF-IDF with logistic regression, 5-fold cross-validation on the training data) got 85% right on these 12, against 94% to 96% on three random groups of 12. Gemini has not been measured.

## What is compared

| Arm | What it does | Status |
|---|---|---|
| A. Baseline | One hand-written prompt, no optimization | Suggested |
| B. Blind evolution | EvoPrompt genetic algorithm: pick two parents, favoring the better ones, then have the LLM combine them and mutate the result | Approved |
| C. Evolution with reflection | Same as B, plus a mutation in which the LLM reads the prompt's mistakes and proposes a targeted fix, as in GEPA | Approved |
| D. One-shot reflection (no evolution) | Baseline → a single reflective mutation reading up to 8 errors from `evolution.csv` fold 0, with no population or generations. Added **after** the initial 1× `test.csv` evaluation to test whether the population matters | Added post-1× |

B and C must cost the same. **Approved.** Suggested measure: total tokens billed, including the calls that write and critique prompts, not only the classification calls.

## Design of the evolution

| Part | Proposal | Status |
|---|---|---|
| Individual | A prompt split into blocks (role, instructions, examples, format), so crossover swaps meaningful parts | Suggested |
| Mutation | Gemini rewrites one block | Suggested |
| Fitness | Accuracy minus a penalty for prompt length (Occam's razor as code) | Suggested |
| Cost | Small population, cached evaluations, and hard spending caps per run and across the project ($40 USD initial budget + Cloud Billing alert) | Approved ($40 USD) / Suggested (controls) |
| Gemini model for classifying and for rewriting | `gemini-3.8-flash` for classifying and `gemini-helium` for rewriting/reflection, via the `google-genai` SDK on Vertex AI with ADC (no API keys) | Approved |
| Population, generations, penalty weight, per-run budget | Population 8, up to 6 generations, elitism 2, stratified minibatch of 60 examples (5/intent across 2 folds of `evolution.csv`), penalty `0.025` per 1,000 chars, fair budget of 750k tokens/run (~$2–3 USD) | Approved |

For scale: EvoPrompt used a population of 10 for 10 iterations. With 120 evolution examples, that is up to 13,200 classification calls per run, for one language and one seed (10 initial prompts plus 100 new ones, 120 calls each). Caching only saves repeated prompts. Scoring on a sample of the 120 would cut this.

## Experiments

1. **Baseline.** Measure arm A in both languages. If it is already close to the ceiling, revisit the task before spending on evolution. **Suggested.**
2. **Blind against reflective, at equal cost.** Run B and C from the same initial population and with the same budget. Plot the best validation score against tokens spent. This answers the article's main question. **Approved** as a comparison; the plot and the shared start are **suggested**.
3. **Does the prompt cross languages?** Take the prompt evolved in English and test it in Portuguese, and the reverse. Compare it with the one evolved in the target language. **Suggested.**
4. **Does the length penalty help?** Repeat the best arm without the penalty and compare accuracy and prompt length. **Suggested.** *(Note: as executed, this also removed the conciseness hint in the operators.)*
5. **5× scale stress test (exploratory, 1 seed, EN).** Repeat B and C in EN (`seed=42`) with population 12, elitism 3, up to 15 generations, and 3.75M fair tokens/arm. **Added after the 1× `test.csv` results.**
6. **Arm D (one-shot reflection without evolution, 3 seeds × 2 languages).** Test whether showing errors to the LLM once matches Arm C. **Added after the 1× `test.csv` results.**

## Protocol

1. Compute fitness only on `evolution.csv`. The reflection step may read only the mistakes made there.
2. Choose the final prompt of each run on `validation.csv`.
3. Run `test.csv` once per final prompt, at the end. Never use it to choose anything.
4. Run each arm with at least 3 random seeds and report every run, not only the best.
5. Record the model version, temperature, seed, prompts, tokens and cost of each run.

Report accuracy, macro F1, a confusion matrix, prompt length and total cost, per language.

**How much the numbers can tell.** With 479 test examples and accuracy near 80%, the 95% margin is about 3.6 points either way. With 120 validation examples it is about 7 points. Compare arms example by example (McNemar's test or a paired bootstrap), and do not claim a winner on a small gap.

## Risks to state in the article

- The evolution and validation examples were cleaned, but the test keeps the original labels, some of them ambiguous. Expect the test score to be lower than the validation score.
- Banking77 often labels a declined online purchase as a declined transfer (18 of 24 cases found in the training pool). Those examples were removed from evolution and validation, but similar ones remain in the test. This may cap the score of any prompt.
- Banking77 has been public since 2020, so Gemini may have seen it in training. All arms are affected, so compare them with each other and do not read the absolute score as new-data performance.
- The gain may be small. In one [published test](https://arxiv.org/pdf/2605.26275) with all 77 intents, GEPA raised agreement with the labels (kappa) from 0.79 to 0.82.

## Ideas for the article (suggested)

- Translation creates leakage: different English sentences can become the same sentence in Portuguese. See `data/README.md`.
- PUPA, a privacy task used in the GEPA paper, is reserved for a second article. Its license still needs checking.
