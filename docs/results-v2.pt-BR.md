# Resultados da Fase 2: Testando os Limites da Reflexão em 1 Passo

[English](results-v2.md)

Todas as métricas, prompts e predições exemplo a exemplo da Fase 2 estão arquivadas em formato público e sanitizado em [results/](../results/README.md) (`summary_v2.json` e `test_predictions_v2.json`), permitindo verificar cada tabela, p-valor exato de McNemar, IC de bootstrap pareado e custo operacional sem refazer chamadas na nuvem.

- **Protocolo pré-registrado:** [docs/experiments-v2.pt-BR.md](experiments-v2.pt-BR.md) (travado em `N = 10` por fator no Experimento 2.1 antes de rodar `test.csv`).
- **Modelos:** classificador padrão `gemini-3.8-flash` (`temperature=0.0`, `thinking_level=LOW`); otimizador padrão `gemini-helium`; otimizador de autorreflexão `gemini-3.8-flash` (Exp 2.2); classificador alternativo `gemini-helium` (`thinking_level=MINIMAL`, Exp 2.3), via SDK `google-genai` no Vertex AI com ADC (sem API keys).
- **Referências da Fase 1 em `test.csv` (479 exemplos):** Baseline A = **74,95%** EN / **73,90%** PT-BR; Braço D limpo (otimizador `gemini-helium`) = **77,87%** EN (`77,66% / 80,38% / 75,57%`) / **78,85%** PT-BR (`79,96% / 78,50% / 78,08%`).
- **Custo:** a Fase 2 consumiu **US$ 40,30** (total acumulado do projeto: **US$ 99,78 / US$ 100,00** somando Fase 1 + Fase 2, em taxas conservadoras padrão).

---

## 1. Experimento 2.1: Decomposição de Variância e Seleção Melhor-de-K (EN, `N = 10`)

O Baseline A cometeu `16` erros nos 120 exemplos de `evolution.csv` (EN). Separamos a variância do Braço D em dois fatores:
- **Fator A (Estocasticidade da reescrita):** manteve os mesmos 8 erros do baseline fixos (`seed=42`, fold 0) e gerou `10` reescritas independentes com `temperature=0.5` (mais 1 referência determinística `temperature=0.0`: `78,50%` no teste, `90,83%` na validação, `1.934c`).
- **Fator B (Sensibilidade à amostra de erros):** manteve o otimizador determinístico (`temperature=0.0`) e sorteou `10` subconjuntos diferentes de 8 erros a partir dos 16 erros de `evolution.csv`.

| Fator (`N = 10`, EN) | Média (`test.csv`) | Desvio padrão (`test.csv`) | Amplitude (`test.csv`) | Tamanho médio |
|---|---:|---:|---|---:|
| **Fator A** (8 erros fixos, `temp=0.5`) | **79,96%** | **0,93 pp** | `78,50%–81,63%` | 1.687c |
| **Fator B** (8 erros sorteados, `temp=0.0`) | **78,89%** | **1,46 pp** | `76,62%–80,79%` | 1.598c |

- **Origem da variância:** *quais 8 erros você escolhe mostrar ao modelo* gerou uma variância **2,49× maior** (`1,46² / 0,93²`) do que a estocasticidade da reescrita em `temperature=0.5`.

### Simulação offline de Melhor-de-K em `validation.csv` (2.000 reamostragens)

| Conjunto de candidatos | `K = 1` (val → teste ± DP) | `K = 3` (val → teste ± DP) | `K = 5` (val → teste ± DP) |
|---|---|---|---|
| **Fator A** (8 erros fixos, 10 prompts) | `90,50%` → **79,97%** (`±0,90`) | `92,42%` → **80,55%** (`±0,81`) | `93,31%` → **80,75%** (`±0,63`) |
| **Fator B** (amostras diferentes de erros, 10 prompts) | `89,74%` → **78,89%** (`±1,38`) | `90,22%` → **78,78%** (`±1,63`) | `90,41%` → **78,20%** (`±1,60`) |
| **Combinado** (todos os 20 candidatos) | `90,11%` → **79,43%** (`±1,24`) | `91,45%` → **79,89%** (`±1,44`) | `92,11%` → **80,15%** (`±1,33`) |

- Escolher o melhor de `K = 3–5` reescritas sobre uma amostra **fixa** de erros trouxe ganho modesto no teste (`+0,78 pp`) e reduziu o desvio padrão (`0,90 → 0,63 pp`).
- Entre amostras **diferentes** de erros (Fator B), selecionar na validação de 120 exemplos **piorou** a acurácia no teste (`78,89% → 78,20%`), porque um candidato (`resamp8_t0_r5`) obteve a maior nota na validação (`90,83%`) e a pior no teste (`76,62%`). Uma validação de 120 exemplos tem ruído demais para ranquear prompts gerados de recortes de erro diferentes.

---

## 2. Experimento 2.2: Autorreflexão (`gemini-3.8-flash` vs. `gemini-helium` como otimizador)

O Braço D foi reexecutado nos mesmos subconjuntos de erros do fold 0 (`seeds 42, 43, 44`), substituindo o otimizador `gemini-helium` pelo próprio `gemini-3.8-flash`.

#### Inglês (EN)
| Seed | Validação | Acurácia (`test.csv`) | IC 95% (Wilson) | Macro F1 | Tamanho | vs. Baseline A (`p`) | vs. Braço D Helium (`p`) |
|---|---:|---:|---|---:|---:|---:|---:|
| `s42` | 91,67% | 79,96% | `[76,1%, 83,3%]` | 0,7988 | 1.699c | `+5,01 pp` (`0,0005`) | `+2,30 pp` (`0,0801`) |
| `s43` | 93,33% | **82,88%** | `[79,3%, 86,0%]` | **0,8283** | 1.845c | `+7,93 pp` (`<0,0001`) | `+2,51 pp` (`0,0227`) |
| `s44` | 92,50% | 77,45% | `[73,5%, 81,0%]` | 0,7729 | 1.693c | `+2,51 pp` (`0,0169`) | `+1,88 pp` (`0,0931`) |
| **Média (3 seeds)** | **92,50%** | **80,10%** | — | **0,8000** | **1.746c** | **+5,15 pp** `[+3,06, +7,38]` | **+2,23 pp** `[+0,97, +3,55]` |

#### Português do Brasil (PT-BR)
| Seed | Validação | Acurácia (`test.csv`) | IC 95% (Wilson) | Macro F1 | Tamanho | vs. Baseline A (`p`) | vs. Braço D Helium (`p`) |
|---|---:|---:|---|---:|---:|---:|---:|
| `s42` | 90,00% | 79,33% | `[75,5%, 82,7%]` | 0,7930 | 1.766c | `+5,43 pp` (`0,0002`) | `−0,63 pp` (`0,6776`) |
| `s43` | 92,50% | **79,54%** | `[75,7%, 82,9%]` | **0,7950** | 1.684c | `+5,64 pp` (`0,0003`) | `+1,04 pp` (`0,3833`) |
| `s44` | 91,67% | 76,83% | `[72,8%, 80,4%]` | 0,7687 | 1.970c | `+2,92 pp` (`0,0288`) | `−1,25 pp` (`0,3616`) |
| **Média (3 seeds)** | **91,39%** | **78,57%** | — | **0,7856** | **1.807c** | **+4,66 pp** `[+2,23, +7,10]` | **−0,28 pp** `[−1,60, +1,04]` |

- **Conclusão:** **não é preciso um modelo otimizador mais forte separado.** O próprio `gemini-3.8-flash` refletindo sobre seus erros **superou** o `gemini-helium` em inglês (`+2,23 pp`, IC 95% `[+0,97, +3,55]`, atingindo `82,88%` na `s43` — a maior nota de todo o projeto) e **empatou** em português (`−0,28 pp`, IC 95% `[−1,60, +1,04]`).

---

## 3. Experimento 2.3: Portabilidade entre Modelos (Troca para `gemini-helium`)

O Baseline A e os prompts do Braço D da Fase 1 (refletidos para o `gemini-3.8-flash`) foram avaliados **sem nenhuma alteração** no `gemini-helium` (`temperature=0.0`, `thinking_level=MINIMAL`) sobre `test.csv`.

| Idioma | Prompt | Acurácia (`gemini-helium`) | IC 95% (Wilson) | Macro F1 | Delta vs. Base Helium (`p`) | Ganho original no Flash |
|---|---|---:|---|---:|---:|---:|
| **EN** | Baseline A | **78,91%** | `[75,0%, 82,3%]` | 0,7859 | — | — |
| EN | Braço D (`s42`) | 82,25% | `[78,6%, 85,4%]` | 0,8214 | `+3,34 pp` (`0,0139`) | `+2,71 pp` |
| EN | Braço D (`s43`) | 82,25% | `[78,6%, 85,4%]` | 0,8220 | `+3,34 pp` (`0,0113`) | `+5,43 pp` |
| EN | Braço D (`s44`) | 80,79% | `[77,0%, 84,1%]` | 0,8080 | `+1,88 pp` (`0,0784`) | `+0,63 pp` |
| **EN** | **Média Braço D** | **81,76%** | — | **0,8171** | **+2,85 pp** `[+0,97, +4,80]` | **+2,92 pp** |
| **PT-BR** | Baseline A | **75,57%** | `[71,5%, 79,2%]` | 0,7514 | — | — |
| PT-BR | Braço D (`s42`) | 80,38% | `[76,6%, 83,7%]` | 0,8026 | `+4,80 pp` (`0,0002`) | `+6,05 pp` |
| PT-BR | Braço D (`s43`) | 80,58% | `[76,8%, 83,9%]` | 0,8053 | `+5,01 pp` (`0,0001`) | `+4,59 pp` |
| PT-BR | Braço D (`s44`) | 79,75% | `[75,9%, 83,1%]` | 0,7939 | `+4,18 pp` (`0,0017`) | `+4,18 pp` |
| **PT-BR** | **Média Braço D** | **80,24%** | — | **0,8006** | **+4,66 pp** `[+2,64, +6,82]` | **+4,94 pp** |

- **Conclusão:** praticamente **100% do ganho da reflexão em 1 passo se manteve intacto** ao trocar de classificador (`+2,85 pp` vs. `+2,92 pp` em EN; `+4,66 pp` vs. `+4,94 pp` em PT-BR). As regras aprendidas capturam fronteiras da tarefa, não manias do Flash.

---

## 4. Experimento 2.4: Rótulos Limpos vs. Rótulos Sem Revisão (`data/draft/evolution.csv`)

O Braço D foi reexecutado usando erros medidos no conjunto **não revisado** `data/draft/evolution.csv` (antes das 47 substituições registradas em `data/decisions.csv`) e avaliado no `test.csv` oficial intacto.

#### Inglês (EN)
| Seed | Erros no Fold-0 (draft) | Validação (limpa) | Acurácia (`test.csv`) | IC 95% (Wilson) | Macro F1 | Sujo vs. Base (`p`) | Limpo − Sujo (`p`) |
|---|---:|---:|---:|---|---:|---:|---:|
| `s42` | 16 | 86,67% | 75,16% | `[71,1%, 78,8%]` | 0,7493 | `+0,21 pp` (`1,0000`) | `+2,51 pp` (`0,1189`) |
| `s43` | 14 | 83,33% | 73,70% | `[69,6%, 77,4%]` | 0,7369 | `−1,25 pp` (`0,4709`) | `+6,68 pp` (`0,0001`) |
| `s44` | 13 | 85,83% | 75,57% | `[71,5%, 79,2%]` | 0,7534 | `+0,63 pp` (`0,7111`) | `0,00 pp` (`1,0000`) |
| **Média** | — | **85,28%** | **74,81%** | — | **0,7465** | **−0,14 pp** `[−2,23, +1,95]` | **+3,06 pp** `[+1,32, +4,87]` |

#### Português do Brasil (PT-BR)
| Seed | Erros no Fold-0 (draft) | Validação (limpa) | Acurácia (`test.csv`) | IC 95% (Wilson) | Macro F1 | Sujo vs. Base (`p`) | Limpo − Sujo (`p`) |
|---|---:|---:|---:|---|---:|---:|---:|
| `s42` | 16 | 90,00% | 78,08% | `[74,2%, 81,6%]` | 0,7784 | `+4,18 pp` (`0,0008`) | `+1,88 pp` (`0,1078`) |
| `s43` | 15 | 85,83% | 73,49% | `[69,4%, 77,2%]` | 0,7377 | `−0,42 pp` (`0,8974`) | `+5,01 pp` (`0,0015`) |
| `s44` | 17 | 85,00% | 76,41% | `[72,4%, 80,0%]` | 0,7623 | `+2,51 pp` (`0,0730`) | `+1,67 pp` (`0,2430`) |
| **Média** | — | **86,94%** | **75,99%** | — | **0,7595** | **+2,09 pp** `[−0,07, +4,24]` | **+2,85 pp** `[+1,46, +4,31]` |

- **Onde os erros se concentraram:** das 47 trocas em `data/decisions.csv`, as intenções originais mais afetadas foram `declined_transfer` (11), `transfer_not_received_by_recipient` (7), `pending_transfer` (6), `top_up_reverted` (5), `reverted_card_payment?` (5) e `beneficiary_not_allowed` (4). Em `test.csv` (EN, média de erros por seed), o Braço D sujo errou sistematicamente mais que o Braço D limpo exatamente nesses pares de fronteira: `beneficiary_not_allowed → failed_transfer` (`15,7` vs. `12,0`), `reverted_card_payment? → declined_card_payment` (`11,3` vs. `7,0`), `top_up_reverted → top_up_failed` (`12,3` vs. `10,0`) e `pending_transfer → transfer_timing` (`8,7` vs. `6,3`).
- **Conclusão:** limpar 47 rótulos de treino **não** prejudicou a transferência para o `test.csv` oficial intacto — pelo contrário, foi o que fez a reflexão funcionar. Refletir sobre rótulos sujos **zerou completamente o ganho em inglês** (`−0,14 pp` vs. Baseline) e **cortou o ganho em português pela metade** (`+2,09 pp`, IC cruzando zero). O Braço D limpo venceu o sujo por **`+3,06 pp` (`[+1,32, +4,87]`) em EN** e **`+2,85 pp` (`[+1,46, +4,31]`) em PT-BR**.

---

## 5. Experimento 2.5: Abstenção e Calibração para Produção (`test.csv`)

O Baseline A e as 3 seeds do Braço D foram avaliados com saída estruturada calibrada (`intent`, `runner_up`, `confidence ∈ {high, medium, low}`, `should_escalate`). O custo operacional por ticket atribui `roteamento automático correto = 0`, `escalonamento humano = 1` e `roteamento automático errado = c_err ∈ {3, 5}`.

| Idioma / Prompt | Top-1 Forçado | Top-2 Recall (todos) | Custo Forçado (`3×` / `5×`) | Cobertura (`high`) | Acurácia Seletiva (`high`) | Top-2 nos Escalados | Custo `high` (`3×` / `5×`) | `should_escalate` Cob / Ac. Sel / Custo `3×` |
|---|---:|---:|---|---:|---:|---:|---|---|
| **EN Baseline** | 75,57% | 87,68% | `0,733` / `1,221` | 73,07% | 82,29% | 75,97% | `0,658` / `0,917` | `80,79%` / `79,84%` / `0,681` |
| **EN Braço D (média 3 seeds)** | **78,98%** | **89,70%** | **`0,631`** / **`1,051`** | **74,88%** | **85,95%** | **80,51%** | **`0,566`** / **`0,777`** | **`83,79%`** / **`82,53%`** / **`0,601`** |
| **PT-BR Baseline** | 75,16% | 86,22% | `0,745` / `1,242` | 77,87% | 80,43% | 73,58% | `0,679` / `0,983` | `84,97%` / `78,62%` / `0,695` |
| **PT-BR Braço D (média 3 seeds)** | **79,47%** | **90,12%** | **`0,616`** / **`1,027`** | **79,40%** | **85,03%** | **79,14%** | **`0,563`** / **`0,801`** | **`87,75%`** / **`82,48%`** / **`0,584`** |

- **A calibração funciona de saída:** no Baseline A, a acurácia cai nitidamente por faixa de confiança (`high: 82,3%`, `medium: 61,6%`, `low: 29,4%` em EN; `high: 80,4%`, `medium: 61,5%`, `low: 26,7%` em PT-BR).
- **Sem trade-off entre cobertura e acurácia:** sob a política mais conservadora (`high` apenas), o Braço D melhorou **ao mesmo tempo** a cobertura automática (`+1,8 pp` EN, `+1,5 pp` PT-BR) **e** a acurácia seletiva (`+3,66 pp` EN, `+4,60 pp` PT-BR), cortando o custo esperado (`3×`) em **13,9% em EN** (`0,658 → 0,566`) e **17,0% em PT-BR** (`0,679 → 0,563`) frente ao baseline calibrado — e em **22,7% EN / 24,5% PT-BR** frente ao roteamento forçado sem abstenção.
- **Qualidade do encaminhamento humano:** cerca de **79% a 81%** dos tickets escalados já chegam ao atendente com a intenção correta entre as duas candidatas (`intent` + `runner_up`), permitindo triagem rápida em dois cliques.
