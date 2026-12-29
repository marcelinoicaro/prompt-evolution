# Resultados

[English](results.md)

Todos os números, prompts vencedores e predições exemplo a exemplo estão arquivados em formato público e sanitizado em [results/](../results/README.md) (`summary.json` e `test_predictions.json`), permitindo verificar cada métrica, teste de McNemar e intervalo de confiança sem refazer chamadas na nuvem.

- **Modelos:** `gemini-3.8-flash` (`temperature=0.0`, `thinking_level=LOW`) para classificação; `gemini-helium` para operadores genéticos e reflexão, via SDK `google-genai` no Vertex AI com ADC (sem API keys).
- **Configuração da evolução 1× (Opção 1):** população `8`, elitismo `2`, minibatch estratificado de `60` exemplos (5/intenção em 2 folds de `evolution.csv`), penalidade de tamanho `0,025` por 1.000 caracteres, teto justo alvo de `750k` tokens por execução (contando classificação e otimização na evolução; **não inclui** avaliações de validação nem de teste).
- **Nota sobre igualdade aproximada de custo:** como cada execução conclui o lote da geração antes de parar, o Braço C usou em média **+3,3% mais tokens justos** que o Braço B (`796k` vs. `771k`, chegando a `892k` em PT `seed=44` vs. `827k`).
- **Nota de protocolo sobre o conjunto de teste:** os Experimentos 1–4 rodaram `test.csv` uma vez ao fim da bateria 1×. O Experimento 5 (escala 5×) e o Braço D (reflexão em 1 passo) foram concebidos e rodados **depois** que esses resultados do teste já eram conhecidos — ainda que seus prompts tenham sido selecionados/gerados exclusivamente em `evolution.csv` e `validation.csv`.
- **Custo total do projeto (Experimentos 1–4: US$ 37,03 + Escala 5×: US$ 17,26 + Braço D: US$ 5,19):** **US$ 59,48 / US$ 60,00** (taxas conservadoras padrão).

---

## 1. Experimento principal: A (Base), B (Às cegas), C (Reflexão GA) e D (1 reflexão sem evolução)

### Avaliação oficial em `test.csv` (479 exemplos)

#### Inglês (EN)
| Braço / Seed | Acurácia (`test.csv`) | IC 95% (Wilson) | Macro F1 | Tamanho | Validação | Tokens justos (evo) |
|---|---:|---|---:|---:|---:|---:|
| **A. Baseline** (à mão) | **74,95%** | `[70,9%, 78,6%]` | 0,7470 | 862c | 87,50% | — |
| B. Às cegas (`s42`) | 75,37% | `[71,3%, 79,0%]` | 0,7520 | 678c | 86,67% | 758k |
| B. Às cegas (`s43`) | 75,99% | `[72,0%, 79,6%]` | 0,7584 | 1.202c | 86,67% | 750k |
| B. Às cegas (`s44`) | 74,32% | `[70,2%, 78,0%]` | 0,7395 | 639c | 88,33% | 768k |
| **B. Média (3 seeds)** | **75,23%** | — | **0,7500** | **840c** | **87,22%** | **759k** |
| C. Reflexão GA (`s42`) | 77,45% | `[73,5%, 81,0%]` | 0,7729 | 1.723c | 92,50% | 760k |
| C. Reflexão GA (`s43`) | 78,08% | `[74,2%, 81,6%]` | 0,7790 | 1.690c | 89,17% | 771k |
| C. Reflexão GA (`s44`) | 76,41% | `[72,4%, 80,0%]` | 0,7639 | 1.631c | 90,83% | 797k |
| **C. Média (3 seeds)** | **77,31%** | — | **0,7719** | **1.681c** | **90,83%** | **776k** |
| D. 1 reflexão, sem GA (`s42`) | 77,66% | `[73,7%, 81,2%]` | 0,7760 | 1.466c | 88,33% | ~27k |
| D. 1 reflexão, sem GA (`s43`) | **80,38%** | `[76,6%, 83,7%]` | **0,8032** | 1.392c | 90,00% | ~27k |
| D. 1 reflexão, sem GA (`s44`) | 75,57% | `[71,5%, 79,2%]` | 0,7535 | 1.681c | 90,00% | ~27k |
| **D. Média (3 seeds)** | **77,87%** | — | **0,7776** | **1.513c** | **89,44%** | **~27k** |

Comparações pareadas em `test.csv` (EN — ICs agrupados de bootstrap valem para estes prompts fixos nos 479 exemplos, não para novas execuções):
- **C vs. B:** média **+2,09 pp**, IC 95% **`[+0,42, +3,83]`** (por seed: `p = 0,0755`, `0,1641`, `0,1102` — nenhuma seed significativa sozinha).
- **C vs. A:** média **+2,37 pp**, IC 95% **`[+0,35, +4,45]`** (por seed: `p = 0,0428`, `0,0400`, `0,2649`).
- **D vs. A:** média **+2,92 pp**, IC 95% **`[+0,77, +5,22]`** (por seed: `p = 0,0919`, `0,0003`, `0,7283`).
- **C vs. D (evolução vs. 1 reflexão):** média **−0,56 pp**, IC 95% **`[−2,02, +0,77]`** — **empate na média**. Em EN, D gerou prompts **10% menores** que C (`1.513c` vs. `1.681c`); a menor amplitude de C (`1,7 pp` vs. `4,8 pp`) envolve apenas 3 seeds e não é estatisticamente significativa (`p ≈ 0,22`, teste F aproximado bilateral).

#### Português do Brasil (PT-BR)
| Braço / Seed | Acurácia (`test.csv`) | IC 95% (Wilson) | Macro F1 | Tamanho | Validação | Tokens justos (evo) |
|---|---:|---|---:|---:|---:|---:|
| **A. Baseline** (à mão) | **73,90%** | `[69,8%, 77,6%]` | 0,7365 | 1.002c | 86,67% | — |
| B. Às cegas (`s42`) | 73,90% | `[69,8%, 77,6%]` | 0,7365 | 1.002c | 86,67% | 761k |
| B. Às cegas (`s43`) | 74,95% | `[70,9%, 78,6%]` | 0,7472 | 884c | 89,17% | 763k |
| B. Às cegas (`s44`) | 74,74% | `[70,7%, 78,4%]` | 0,7448 | 910c | 88,33% | 827k |
| **B. Média (3 seeds)** | **74,53%** | — | **0,7428** | **932c** | **88,06%** | **784k** |
| C. Reflexão GA (`s42`) | 78,91% | `[75,0%, 82,3%]` | 0,7883 | 1.602c | 90,83% | 787k |
| C. Reflexão GA (`s43`) | 78,91% | `[75,0%, 82,3%]` | 0,7890 | 1.907c | 90,00% | 772k |
| C. Reflexão GA (`s44`) | 78,91% | `[75,0%, 82,3%]` | 0,7883 | 1.423c | 90,83% | 892k |
| **C. Média (3 seeds)** | **78,91%** | — | **0,7885** | **1.644c** | **90,55%** | **817k** |
| D. 1 reflexão, sem GA (`s42`) | **79,96%** | `[76,1%, 83,3%]` | **0,7993** | 1.974c | 88,33% | ~33k |
| D. 1 reflexão, sem GA (`s43`) | 78,50% | `[74,6%, 81,9%]` | 0,7850 | 2.343c | 90,83% | ~33k |
| D. 1 reflexão, sem GA (`s44`) | 78,08% | `[74,2%, 81,6%]` | 0,7794 | 1.994c | 90,83% | ~33k |
| **D. Média (3 seeds)** | **78,85%** | — | **0,7879** | **2.104c** | **90,00%** | **~33k** |

Comparações pareadas em `test.csv` (PT-BR — ICs agrupados válidos para estes prompts fixos):
- **C vs. B:** média **+4,38 pp**, IC 95% **`[+2,64, +6,26]`** (`p = 0,0001`, `0,0026`, `0,0005`).
- **C vs. A:** média **+5,01 pp**, IC 95% **`[+2,99, +7,17]`** (`p <= 0,0001` nas 3 seeds).
- **D vs. A:** média **+4,94 pp**, IC 95% **`[+2,78, +7,17]`** (`p < 0,0001`, `0,0038`, `0,0003`).
- **D vs. B:** média **+4,31 pp**, IC 95% **`[+2,37, +6,33]`** (`p < 0,0001`, `0,0270`, `0,0070`).
- **C vs. D (evolução vs. 1 reflexão):** média **+0,07 pp**, IC 95% **`[−1,39, +1,53]`** — **empate técnico na média**. Em PT-BR, C gerou prompts menores (`1.644c` vs. `2.104c`), mas os três `78,91%` idênticos são coincidência numérica: os 3 prompts discordam entre si em **26 a 32 exemplos** do `test.csv`.
- **Razão de custo C / D (excluindo validação):** comparando seed a seed, o Braço D usou **23× a 30× menos tokens** e custou **20× a 27× menos**.

---

## 2. Experimento 3: Transferência entre idiomas

| Direção | Validação (média 3 seeds) | Validação nativa | Teste (`test.csv`, `seed=42`) | Macro F1 (`test.csv`) |
|---|---:|---:|---:|---:|
| **EN → PT** | **91,39%** | 90,55% (`+0,84 pp`) | **78,91%** (`[75,0%, 82,3%]`) | 0,7879 |
| **PT → EN** | **92,50%** | 90,83% (`+1,67 pp`) | **79,33%** (`[75,5%, 82,7%]`) | **0,7945** |

---

## 3. Experimento 4: Ablação da penalidade de tamanho (`seed=42`)

Esta ablação alterou **duas coisas ao mesmo tempo** (zerou `length_penalty = 0,0` e removeu a instrução de concisão de `<= 1.500 chars` nos operadores) e consumiu **+20% a +26% mais tokens justos** (`956k` vs. `760k` em EN; `943k` vs. `787k` em PT). As diferenças de acurácia em validação correspondem a **1 exemplo** em EN e **3 exemplos** em PT (em 120):

| Idioma | Com penalidade + concisão | Sem penalidade nem concisão | Delta acurácia (val) | Delta tamanho | Tokens justos |
|---|---|---|---|---|---|
| **EN** | **92,50%** (111/120, `1.723c`) | 91,67% (110/120, `2.605c`) | −0,83 pp (−1 ex.) | +882c (+51%) | 956k (+25,8%) |
| **PT-BR** | 90,83% (109/120, `1.602c`) | **93,33%** (112/120, `3.034c`) | +2,50 pp (+3 ex.) | +1.432c (+89%) | 943k (+19,9%) |

---

## 4. Experimento 5 (exploratório, 1 seed, 1 idioma): Escala 5× (EN, `seed=42`, `pop=12`)

Rodado após os resultados 1× para testar se 5× mais tokens (`3,75M`) e população maior (`12`) permitiriam ao Braço B alcançar o Braço C:

| Braço / Escala (EN, `seed=42`) | Tokens justos | Gerações | Validação | Teste (`test.csv`, 479) | Macro F1 (`test`) | Tamanho |
|---|---:|---:|---:|---:|---:|---:|
| A. Baseline | — | 0 | 87,50% | 74,95% | 0,7470 | 862c |
| B. Às cegas (`1×`, `pop=8`) | 758k | 3 | 86,67% | 75,37% | 0,7520 | 678c |
| C. Reflexão GA (`1×`, `pop=8`) | 760k | 2 | 92,50% | 77,45% | 0,7729 | 1.723c |
| **B. Às cegas (`5×`, `pop=12`)** | 3,80M | 11 | **85,83%** | **74,74%** (`[70,7%, 78,4%]`) | 0,7459 | 729c |
| **C. Reflexão GA (`5×`, `pop=12`)** | 3,81M | 8 | **95,83%** | **79,33%** (`[75,5%, 82,7%]`) | **0,7922** | 1.781c |

- **C 5× vs. B 5× em `test.csv`:** **+4,59 pp** (`33` vs. `11` discordantes, IC 95% `[+1,88%, +7,31%]`, McNemar **`p = 0,0013`**).
- **C 5× vs. C 1× em `test.csv`:** **+1,88 pp** (`16` vs. `7` discordantes, McNemar `p = 0,0931` — sugestivo, não significativo a `α = 0,05`).

---

## 5. Sinais de teto prático em `test.csv`

- **67 de 479 exemplos em inglês (14,0%)** foram errados por **todos os 12 prompts** (Baseline + 3×B + 3×C + 3×D + B 5× + C 5×; sem o Braço D eram `73/479`). Em português, **73 de 479 (15,2%)** foram errados por todos os **10 prompts** (Baseline + 3×B + 3×C + 3×D; sem o Braço D eram `84/479`). Isso sugere um teto prático nesta tarefa/modelo, sem provar isoladamente quanto vem de ruído de rótulo versus ambiguidade real.
- A confusão `declined_transfer → declined_card_payment` praticamente não mudou: `11` no baseline EN, `11/11/10` nas seeds 42/43/44 de C 1× e `11` em C 5× (`10` no baseline PT e `10/10/11` em C 1×) — representando ~2,3 pp do total.
