# ColImpact – Column Impact Analysis Tool

Análise não linear (NLG + NLF) de pilares de concreto armado sujeitos a carregamentos laterais,
incluindo impacto de veículos por Forças Estáticas Equivalentes (FEE).

**Programador:** José Matheus de Castro Rodrigues · Recife / PE, Brasil.

## Executar localmente

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Como usar

Os dados entram na barra lateral e o modelo (seção com armadura, vinculações, cargas, sentidos e cotas) é
redesenhado no topo da página a cada alteração. O impacto de veículo é escolhido por categoria da NBR 6120
(garagens ou vias) ou no modo "Livre".

## Coeficientes de ponderação

γc, γs e γf3 são dados de entrada (seção 4 da barra lateral). Os padrões são os do código original
(1,2 / 1,0 / 1,1). Para comparar com ensaios, use 1,0 nos três.

## Validação com o banco PEER

A página **Validação PEER** lê a tabela de propriedades do
[PEER Structural Performance Database](https://nisee.berkeley.edu/spd/search.html), converte cada ensaio em um
pilar em balanço do ColImpact e calcula a força lateral de ruptura do modelo (momento solicitante com 2ª ordem
NLG & NLF igual ao momento resistente Mrd). Com o arquivo de força-deslocamento do ensaio, compara com o pico
medido e desenha a histerese, a envoltória e a curva do modelo. No modo "Lote", envie vários arquivos para obter a
média e o coeficiente de variação da razão modelo/ensaio.

Limites: o modelo é monotônico (o ensaio é cíclico) e representa só ruptura por flexão.

## Estrutura

| Arquivo | Conteúdo |
|---|---|
| `app.py` | Interface Streamlit |
| `colimpact_core.py` | Cálculo (diferenças finitas, diagrama N-M-1/r, rigidez secante, FSI) |
| `colimpact_modelo.py` | Definição do modelo: impacto da NBR 6120 (Tabelas 13 e 14), armadura por faces, d′, verificações |
| `colimpact_plots.py` | Gráficos de resultados e desenhos do modelo (Matplotlib) |
| `colimpact_validacao.py` | Leitura do banco PEER, conversão ensaio → modelo, capacidade lateral e comparação |
| `pages/1_Validacao_PEER.py` | Página do Streamlit para rodar os ensaios do banco (individual e em lote) |
| `requirements.txt` | Dependências |

## Referências

- ARAÚJO, J. M. *Curso de Concreto Armado*, Vol. 1 e 3. 4. ed. Rio Grande: Dunas, 2014.
- ABNT NBR 6118:2023 – Projeto de estruturas de concreto.
- ABNT NBR 6120:2019 – Ações para o cálculo de estruturas de edificações (impacto de veículos: Tabelas 13 e 14).
- GHALI, A.; NEVILLE, A. *Structural Analysis*. 7. ed. CRC Press, 2017.
- ZIENKIEWICZ, O. C.; MORGAN, K. *Finite Elements and Approximation*. Dover, 2006.
