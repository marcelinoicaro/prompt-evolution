# Experimentos

[English](experiments.md)

Cada item está marcado como **Aprovado**, **Sugestão** (proposta ainda aberta a mudanças) ou **A decidir**.

## Tarefa

Classificar a mensagem de um cliente de banco em uma de 12 intenções, todas em torno da pergunta "cadê o meu dinheiro?". **Aprovado.** A lista está em `data/intents.csv`.

As intenções foram escolhidas porque se confundem com facilidade. Em inglês, um classificador simples (TF-IDF com regressão logística, validação cruzada de 5 partes nos dados de treino) acertou 85% nessas 12, contra 94% a 96% em três grupos de 12 sorteados. O Gemini ainda não foi medido.

## O que é comparado

| Braço | O que faz | Situação |
|---|---|---|
| A. Base | Um prompt escrito à mão, sem otimização | Sugestão |
| B. Evolução às cegas | Algoritmo genético do EvoPrompt: escolhe dois pais, com mais chance para os melhores, e pede ao LLM que os combine e altere o resultado | Aprovado |
| C. Evolução com reflexão | Igual ao B, mais uma mutação em que o LLM lê os erros do prompt e propõe uma correção dirigida, como no GEPA | Aprovado |
| D. Reflexão única (sem evolução) | Baseline → uma única mutação reflexiva sobre até 8 erros do fold 0 de `evolution.csv`, sem população nem gerações. Acrescentado **depois** da avaliação 1× em `test.csv` para isolar se a população importa | Acrescentado pós-1× |

B e C devem custar o mesmo. **Aprovado.** Medida sugerida: total de tokens cobrados, incluindo as chamadas que escrevem e criticam prompts, e não só as de classificação.

## Desenho da evolução

| Parte | Proposta | Situação |
|---|---|---|
| Indivíduo | Um prompt dividido em blocos (papel, instruções, exemplos, formato), para o crossover trocar partes com sentido | Sugestão |
| Mutação | O Gemini reescreve um bloco | Sugestão |
| Fitness | Acerto menos uma penalidade pelo tamanho do prompt (a navalha de Ockham virando código) | Sugestão |
| Custo | População pequena, cache de avaliações e teto rígido de gasto por execução e no projeto (orçamento inicial de US$ 40 + alerta no Cloud Billing) | Aprovado (US$ 40) / Sugestão (controles) |
| Modelo do Gemini para classificar e para reescrever | `gemini-3.8-flash` para classificar e `gemini-helium` para reescrever/refletir, via SDK `google-genai` no Vertex AI com ADC (sem API key) | Aprovado |
| População, gerações, peso da penalidade, orçamento por execução | População 8, até 6 gerações, elitismo 2, minibatch estratificado de 60 exemplos (5/intenção em 2 folds de `evolution.csv`), penalidade `0,025` por 1.000 chars, orçamento justo de 750k tokens/execução (~US$ 2–3) | Aprovado |

Para ter uma ideia da escala: o EvoPrompt usou população de 10 por 10 iterações. Com 120 exemplos de evolução, isso dá até 13.200 chamadas de classificação por execução, para um idioma e uma semente (10 prompts iniciais mais 100 novos, com 120 chamadas cada). O cache só economiza em prompts repetidos. Avaliar com uma amostra dos 120 reduziria esse número.

## Experimentos

1. **Base.** Medir o braço A nos dois idiomas. Se ele já estiver perto do teto, rever a tarefa antes de gastar com evolução. **Sugestão.**
2. **Às cegas contra reflexão, pelo mesmo custo.** Rodar B e C a partir da mesma população inicial e com o mesmo orçamento. Traçar a melhor nota de validação em função dos tokens gastos. Este experimento responde à pergunta principal do artigo. A comparação está **aprovada**; o gráfico e o início comum são **sugestões**.
3. **O prompt atravessa idiomas?** Testar em português o prompt evoluído em inglês, e o inverso. Comparar com o prompt evoluído no próprio idioma. **Sugestão.**
4. **A penalidade por tamanho ajuda?** Repetir o melhor braço sem a penalidade e comparar o acerto e o tamanho do prompt. **Sugestão.** *(Nota: na execução, removeu também a instrução de concisão.)*
5. **Escala 5× (exploratório, 1 seed, EN).** Repetir B e C em EN (`seed=42`) com população 12, elitismo 3, até 15 gerações e 3,75M tokens/braço. **Acrescentado após os resultados 1× em `test.csv`.**
6. **Braço D (reflexão única sem evolução, 3 seeds × 2 idiomas).** Testar se mostrar erros uma única vez ao LLM empata com o Braço C. **Acrescentado após os resultados 1× em `test.csv`.**

## Protocolo

1. Calcular o fitness só em `evolution.csv`. A reflexão só pode ler os erros cometidos ali.
2. Escolher o prompt final de cada execução em `validation.csv`.
3. Rodar `test.csv` uma vez por prompt final, no fim. Nunca usá-lo para escolher nada.
4. Rodar cada braço com pelo menos 3 sementes aleatórias e relatar todas as execuções, não só a melhor.
5. Registrar versão do modelo, temperatura, semente, prompts, tokens e custo de cada execução.

Relatar acurácia, F1 macro, matriz de confusão, tamanho do prompt e custo total, por idioma.

**Quanto os números conseguem dizer.** Com 479 exemplos de teste e acurácia perto de 80%, a margem de 95% é de cerca de 3,6 pontos para cada lado. Com 120 exemplos de validação, é de cerca de 7 pontos. Compare os braços exemplo a exemplo (teste de McNemar ou bootstrap pareado) e não declare vencedor com uma diferença pequena.

## Riscos a informar no artigo

- Os exemplos de evolução e validação foram limpos, mas o teste mantém os rótulos originais, alguns ambíguos. É esperado que a nota do teste fique abaixo da nota da validação.
- O Banking77 costuma rotular compra online recusada como transferência recusada (18 de 24 casos encontrados no treino). Esses exemplos saíram da evolução e da validação, mas há parecidos no teste. Isso pode limitar a nota de qualquer prompt.
- O Banking77 é público desde 2020, então o Gemini pode tê-lo visto no treinamento. Isso afeta todos os braços, então compare um com o outro e não leia a nota absoluta como desempenho em dados novos.
- O ganho pode ser pequeno. Em um [teste publicado](https://arxiv.org/pdf/2605.26275) com as 77 intenções, o GEPA subiu a concordância com os rótulos (kappa) de 0,79 para 0,82.

## Ideias para o artigo (sugestão)

- A tradução cria vazamento: frases diferentes em inglês podem virar a mesma frase em português. Veja `data/README.pt-BR.md`.
- O PUPA, uma tarefa de privacidade usada no artigo do GEPA, está reservado para um segundo artigo. Falta conferir a licença.
