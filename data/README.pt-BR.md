# Datasets

[English](README.md)

O Banking77 é um conjunto de perguntas de clientes de banco online, cada uma rotulada com uma intenção. Estes arquivos usam 12 das 77 intenções. Cada linha traz o mesmo exemplo em inglês e em português do Brasil.

| Arquivo | Linhas | Por intenção | Uso |
|---|---|---|---|
| `evolution.csv` | 120 | 10 | Calcular o fitness |
| `validation.csv` | 120 | 10 | Escolher o prompt final |
| `test.csv` | 479 | 40 (39 em `declined_transfer`) | Só a nota final |
| `reserve.csv` | 1.404 | 93 a 146 | Linhas de treino de sobra, não revisadas |
| `intents.csv` | 12 | | Nomes das intenções nos dois idiomas |
| `decisions.csv` | 58 | | Registro da revisão: linhas mantidas ou trocadas, e por quê |
| `draft/` | | | Os conjuntos antes da revisão e as linhas marcadas como duvidosas |
| `raw/` | | | Arquivos originais, sem alteração |

## Colunas

- `source_row`: linha no arquivo original, contada a partir de 0 (`raw/*/test.csv` para o teste, `raw/*/train.csv` para os demais).
- `text_en`, `text_pt`: a mensagem em cada idioma.
- `intent`, `intent_pt`: o rótulo em cada idioma. Um dos rótulos termina mesmo com interrogação: `reverted_card_payment?`.

Os arquivos estão em UTF-8 e separados por vírgula.

## Como os conjuntos foram montados

1. Ficaram só as 12 intenções. Os dois idiomas coincidem linha a linha.
2. Saíram 54 linhas de treino cujo texto, em qualquer dos idiomas, repete um texto do teste, e 53 que repetem outro texto do treino. Maiúsculas e pontuação foram ignoradas.
3. Foram sorteados 10 exemplos por intenção para evolução e 10 para validação (semente 42).
4. Essas 240 linhas foram revisadas. 58 pareciam duvidosas: 11 ficaram, porque os dados usam aquele rótulo de forma consistente, e 47 foram trocadas por exemplos claros da mesma intenção.
5. O teste oficial foi mantido com os rótulos originais. Uma linha saiu dos dois idiomas porque o texto em português era só "???".

**Os rótulos foram conferidos por quem assina o artigo, com ajuda de uma IA (Claude).** Informe a ajuda da IA em qualquer publicação.

## Problemas conhecidos

- **Vazamento pela tradução.** Frases diferentes em inglês podem virar a mesma frase em português. Olhando só o inglês, havia 7 textos do teste repetidos no treino nessas intenções. Olhando os dois idiomas, 54 linhas de treino precisaram sair.
- **Erros de rótulo.** [Um estudo](https://aclanthology.org/2022.insights-1.19) estima que até 14% dos rótulos originais de treino podem estar errados. A tradução não os corrigiu.
- **Repetições dentro do teste.** Um texto se repete em inglês e 12 se repetem em português, sempre com o mesmo rótulo. Foram mantidos, por ser o teste oficial.
- **Tradução automática.** O texto em português foi traduzido por modelos GPT e depois revisado por pessoas. Restam algumas frases estranhas.

## Refazer os conjuntos

Na raiz do repositório:

```
python scripts/build_sets.py data/raw/en/train.csv data/raw/en/test.csv data/raw/pt-BR/train.csv data/raw/pt-BR/test.csv data/draft
python scripts/apply_review.py data/draft data/decisions.csv data
```

## Licença e créditos

As duas fontes usam [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.pt-br). Mantenha estes créditos se compartilhar os dados. Os arquivos fora de `raw/` foram alterados como descrito acima.

- Inglês: [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets), PolyAI. Casanueva, Temcinas, Gerz, Henderson e Vulic, "Efficient Intent Detection with Dual Sentence Encoders", 2020, [arXiv:2003.04807](https://arxiv.org/abs/2003.04807).
- Português: [BANKING77-PTBR](https://huggingface.co/datasets/c2d-usp/banking77-pt-br). Dimant, G.; Peres, S. M.; Almeida Filho, G. A.; Blay, E. A.; Silva, C. H. C.; Silva, C. V. M., 2025. Programa de Bolsas Itaú (PBI), Centro de Ciência de Dados POLI/USP, com apoio do Itaú Unibanco S.A.
