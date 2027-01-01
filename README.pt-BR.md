# prompt-evolution

[English](README.md)

Um algoritmo genético que otimiza prompts do Gemini. Este repositório acompanha o artigo sobre seleção natural de prompts, previsto para 2 de março de 2027.

**Pergunta principal:** com orçamento parecido, o que melhora mais um prompt: evoluir às cegas, evoluir aprendendo com os erros — ou basta uma única reflexão sem população?

## Objetivos

1. Mostrar como um algoritmo genético pode otimizar um prompt, com o LLM no papel dos operadores genéticos.
2. Comparar a evolução às cegas (estilo EvoPrompt) com a mutação por reflexão (estilo GEPA) pelo mesmo custo.
3. Fazer isso em dois idiomas, inglês e português do Brasil, com os mesmos exemplos.

Posicionamento sugerido: um exemplo didático, pronto para rodar no Google Cloud e comparado com um prompt escrito à mão. Não é uma técnica nova.

## Situação

| Item | Situação |
|---|---|
| Método: algoritmo genético do EvoPrompt como base, mais reflexão estilo GEPA | Aprovado |
| Dataset: Banking77, inglês e português do Brasil, 12 intenções | Aprovado |
| Conjuntos de evolução, validação e teste | Prontos |
| Indivíduo, operadores, fitness e controle de custo | Sugestão, veja [docs/experiments.pt-BR.md](docs/experiments.pt-BR.md) |
| Modelo do Gemini e acesso | `gemini-3.8-flash` (classificação) e `gemini-helium` (reescrita/reflexão), via SDK `google-genai` no Vertex AI com ADC (sem API key) — Aprovado |
| Infraestrutura e orçamento inicial | Terraform mínimo em [infra/terraform/](infra/terraform/README.md) e teto inicial de US$ 40 — Aprovado |
| Prompt de base (Braço A) | Concluído — 74,95% EN / 73,90% PT-BR em `test.csv` |
| Fase 1: Experimentos 1–5 + Braço D (1 reflexão sem evolução) | Concluídos em US$ 59,48 / US$ 60,00 — veja [docs/results.pt-BR.md](docs/results.pt-BR.md) e [results/](results/README.md) |
| Fase 2: Testes de estresse da 1 reflexão (Exps 2.1–2.5, `N = 10`) | Concluídos em US$ 40,30 (US$ 99,78 / US$ 100,00 acumulado) — veja [docs/results-v2.pt-BR.md](docs/results-v2.pt-BR.md) |
| Código da evolução e Fase 2 | Completo em `src/prompt_evolution/` e `scripts/` |

Resumo dos resultados em `test.csv` (479 exemplos):
- **Fase 1 (média de 3 seeds):** **Reflexão GA (77,31% EN / 78,91% PT-BR)** e **Braço D — 1 única reflexão sem evolução (77,87% EN / 78,85% PT-BR, 23×–30× menos tokens e 20×–27× menor custo de otimização, sem contar a validação)** superaram **Evolução às cegas (75,23% EN / 74,53% PT-BR)** e o **Baseline à mão (74,95% EN / 73,90% PT-BR)**.
- **Fase 2 (testes de estresse do Braço D):** a escolha dos 8 erros pareceu variar mais que a estocasticidade da reescrita (`N = 10`, razão amostral `2,49×`, `p ≈ 0,19`, não significativa); **autorreflexão** (`gemini-3.8-flash` reescrevendo a si mesmo) funcionou tão bem quanto `gemini-helium` (**80,10%** EN / **78,57%** PT-BR); os prompts **mantiveram o ganho** no `gemini-helium` (`+2,85 pp` EN / `+4,66 pp` PT-BR, com a ressalva de que o próprio `gemini-helium` os escreveu); refletir em **rótulos sem revisão** (antes das 21 trocas em `evolution.csv`) zerou o ganho em EN (`−0,14 pp`, ficando `3,06 pp` EN / `2,85 pp` PT-BR atrás dos rótulos limpos); e combinar reflexão com **encaminhamento por confiança** aumentou cobertura e acurácia seletiva ao mesmo tempo, cortando o custo esperado em **23%–24%** (erro `3×`) e **36%** (erro `5×`) vs. baseline forçado.

## O que há aqui

- [docs/results.pt-BR.md](docs/results.pt-BR.md) e [docs/results-v2.pt-BR.md](docs/results-v2.pt-BR.md): resultados completos da Fase 1 (Braços A–D, escala 5×) e da Fase 2 (variância, autorreflexão, portabilidade, rótulos sujos vs. limpos e abstenção em produção).
- [results/](results/README.md): arquivo público sanitizado (`summary*.json` e `test_predictions*.json`) para recalcular métricas e gráficos sem chamadas à nuvem.
- [docs/experiments.pt-BR.md](docs/experiments.pt-BR.md) e [docs/experiments-v2.pt-BR.md](docs/experiments-v2.pt-BR.md): desenho dos experimentos e protocolos escritos antes dos testes.
- [data/README.pt-BR.md](data/README.pt-BR.md): os datasets, como foram montados e os problemas conhecidos.
- `data/`: os conjuntos finais, os arquivos originais e o registro da revisão.
- `src/prompt_evolution/`: código-fonte do cliente Vertex AI, controle de orçamento, operadores genéticos, motor de evolução e métricas.
- `scripts/`: scripts para reconstruir os datasets (Python 3 puro), rodar os experimentos e gerar gráficos a partir de `results/`.
- `tests/`: testes unitários offline (sem chamadas à nuvem).
- `infra/terraform/`: configuração mínima do Google Cloud (Vertex AI, service account de menor privilégio sem chaves estáticas e alerta opcional de orçamento).

## Segurança

- **Sem API keys ou chaves JSON de service account:** o projeto usa o SDK `google-genai` no Vertex AI com Application Default Credentials (ADC) ou impersonation de service account.
- **Sem segredos no Git:** `.env`, `terraform.tfvars` e `*.tfstate*` estão no `.gitignore`. Use os arquivos `.example` como ponto de partida.
- **Teto de custo em duas camadas:** alerta de orçamento no Cloud Billing (Terraform) mais corte rígido local no código antes de estourar o orçamento.

## Como reproduzir e próximos passos

- **Recalcular estatísticas e figuras offline (custo zero):** `uv sync --extra charts && uv run python scripts/generate_charts.py && uv run python scripts/generate_charts_v2.py` usando [results/](results/README.md).
- **Rodar os experimentos no seu projeto GCP:** siga [infra/terraform/README.md](infra/terraform/README.md), copie `.env.example` para `.env` e rode os scripts em `scripts/`.
- **Próximo estudo planejado:** aplicar reflexão e evolução a uma tarefa de privacidade (PUPA).

## Referências

- [EvoPrompt](https://arxiv.org/abs/2309.08532)
- [Artigo do GEPA](https://arxiv.org/abs/2507.19457) e [código](https://github.com/gepa-ai/gepa)
- [Promptbreeder](https://arxiv.org/abs/2309.16797)
- [Banking77](https://arxiv.org/abs/2003.04807)
