# Experimentos Fase 2: Testes de Estresse da Reflexão Única (Protocolo Pré-Registrado)

[English](experiments-v2.md)

Este documento pré-registra os cinco sub-experimentos desenhados para testar os limites, a estabilidade e o comportamento em produção da reflexão em 1 passo (Braço D). Todas as hipóteses, controles e métricas ficam definidos aqui **antes** de rodar qualquer avaliação em `test.csv`.

## Regras do protocolo

1. Todo prompt é gerado usando **apenas** `evolution.csv` (ou `data/draft/evolution.csv` no Experimento 2.4).
2. Qualquer seleção de prompt usa **apenas** `validation.csv`.
3. `test.csv` (479 linhas) é avaliado **uma única vez** por bateria, com todos os prompts congelados.
4. Toda execução registra tokens, custo estimado em USD, tamanho do prompt, F1 por classe e predições exemplo a exemplo para testes pareados.

> **Nota de execução (01/01/2027):** a regra 3 mudou na execução de 30/12/2026. Para permitir retomar execuções longas após quedas, o script `scripts/run_v2.py` avaliou cada prompt em `test.csv` logo depois de gerado e salvou o estado em disco. Nenhum resultado do teste foi usado para criar ou escolher prompts. Vale notar também que estas 479 linhas são o mesmo `test.csv` da Fase 1, e este protocolo entrou no GitHub no mesmo commit dos resultados.

## Sub-experimentos

### 2.1 Decomposição da Variância e Seleção Best-of-K (`variance`)
- **Pergunta:** de onde vem a variância entre sementes do Braço D — *de quais 8 erros são mostrados* ou *da aleatoriedade da reescrita*? E escolher a melhor de `K` reflexões em `validation.csv` melhora a nota no teste?
- **Desenho (EN, 2 × N execuções; fixado em N = 10):**
  - **Fator A (aleatoriedade da reescrita):** manter exatamente os mesmos 8 erros do baseline (`seed=42`, fold 0) e gerar `N` reescritas independentes com `temperature=0.5` (mais 1 referência determinística em `temperature=0.0`).
  - **Fator B (sensibilidade à escolha dos erros):** fixar o otimizador em `temperature=0.0` e sortear `N` subconjuntos diferentes de 8 erros do pool completo de erros do baseline em `evolution.csv` (120 linhas).
  - **Checagem Best-of-K offline:** reamostrar subconjuntos de tamanho `K ∈ {1, 3, 5}`, escolher o vencedor em `validation.csv` e medir a acurácia esperada em `test.csv` contra 1 reflexão sorteada ao acaso.

### 2.2 Auto-reflexão vs. Otimizador Mais Forte (`self-reflect`)
- **Pergunta:** o ganho da reflexão se mantém quando o próprio classificador (`gemini-3.8-flash`) reescreve o seu prompt em vez de usar `gemini-helium`?
- **Desenho (EN e PT-BR, 3 seeds `42, 43, 44`):** rodar o Braço D com `optimizer_model = gemini-3.8-flash` exatamente sobre os mesmos subconjuntos de erros do fold 0 usados no Braço D (`gemini-helium`), comparando acurácia, F1 macro e tamanho via McNemar pareado.

### 2.3 Portabilidade Entre Modelos (`model-swap`)
- **Pergunta:** os prompts refletidos para `gemini-3.8-flash` transferem sem alteração para outro modelo classificador, ou ficam ajustados às peculiaridades do Flash?
- **Desenho (EN e PT-BR, 3 seeds):** avaliar o Baseline A e os prompts existentes do Braço D (`seeds 42, 43, 44`) sem alterações em outro classificador no Vertex AI (padrão: `gemini-helium` com `thinking_level=MINIMAL`, configurável via `--alt-model`) em `test.csv`, comparando `Braço D − Baseline` no novo modelo com o ganho original no Flash.

### 2.4 Rótulos Limpos vs. Rótulos Não Revisados (`dirty-labels`)
- **Pergunta:** quanto do ganho do Braço D vem de refletir sobre rótulos **limpos** (`data/evolution.csv`) versus os rótulos originais não revisados do Banking77 (`data/draft/evolution.csv`, antes das 47 trocas)?
- **Desenho (EN e PT-BR, 3 seeds `42, 43, 44`):** rodar o Braço D lendo erros de `data/draft/evolution.csv` (mesma amostragem estratificada de fold 0) e comparar em `test.csv` com o Braço D limpo e o Baseline A, analisando a confusão nos pares mais afetados por `data/decisions.csv`.

### 2.5 Abstenção e Calibração em Produção (`abstention`)
- **Pergunta:** além da acurácia forçada 1-de-12, como Baseline A e Braço D se comparam quando podem se abster / escalar tickets ambíguos sugerindo uma segunda intenção candidata?
- **Desenho (EN e PT-BR, Baseline A + 3 seeds do Braço D):** usar um schema estruturado calibrado (`intent`, `runner_up`, `confidence ∈ {high, medium, low}`, `should_escalate`). Reportar:
  - Acurácia seletiva nos tickets roteados automaticamente e cobertura (% auto-roteado)
  - Recall Top-2 em todos os tickets e entre os escalados
  - Custo operacional esperado por ticket sob multiplicadores de penalidade de erro `c_err ∈ {3, 5}` (onde escalar custa `1,0` e acertar automaticamente custa `0,0`).
