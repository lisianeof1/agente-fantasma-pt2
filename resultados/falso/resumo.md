# Resumo dos resultados dos modelos

- Exemplos: 5000 | atributos numericos: 8 | particoes: 10 | semente: 42
- Exemplos por classe: {0: 1255 (25.1%), 1: 1154 (23.1%), 2: 1298 (26.0%), 3: 721 (14.4%), 4: 572 (11.4%)}
- Referencia (classe mais comum): 25.96%
- Referencia (formula do T1, fantasma ingenuo): 70.80%

## Arvore de decisao
- Melhor profundidade: 5 | acuracia de validacao 71.12% (desvio 1.45)
- Acuracia de treino na melhor profundidade: 71.31%
- Profundidade 1: treino 37.74% | validacao 37.74%
- Profundidade 15: treino 71.45% | validacao 70.34%

## k-NN
- Melhor k do grupo: 18 | acuracia 70.64% (desvio 1.87)
- Melhor k do scikit-learn: 21 | acuracia 70.54% (desvio 1.96)
- k = 1: 55.80% | k = 25: 70.60%
- Maior diferenca grupo x scikit-learn em um mesmo k: 1.74 p.p.

## Confusoes mais comuns (real -> previsto, quantidade)
- Arvore: [(0, 1, 301), (0, 2, 242), (1, 2, 205)]
- k-NN do grupo: [(0, 1, 291), (0, 2, 241), (1, 2, 201)]

## Atributos mais importantes na melhor arvore
- distancia: 37.0%
- tremendo: 31.3%
- acao_derrubar: 26.7%
- horario_madrugada: 1.8%
- idade_idoso: 1.4%
- idade_crianca: 1.3%
- idade_adulto: 0.3%
- sozinho: 0.2%

## Modelo escolhido para o agente: (CSV de teste: nao gravado)

## Arvore de profundidade 3
```
|--- distancia <= 0.50
|   |--- acao_derrubar <= 0.50
|   |   |--- tremendo <= 0.50
|   |   |   |--- class: 2
|   |   |--- tremendo >  0.50
|   |   |   |--- class: 3
|   |--- acao_derrubar >  0.50
|   |   |--- tremendo <= 0.50
|   |   |   |--- class: 3
|   |   |--- tremendo >  0.50
|   |   |   |--- class: 4
|--- distancia >  0.50
|   |--- tremendo <= 0.50
|   |   |--- distancia <= 1.50
|   |   |   |--- class: 1
|   |   |--- distancia >  1.50
|   |   |   |--- class: 0
|   |--- tremendo >  0.50
|   |   |--- distancia <= 1.50
|   |   |   |--- class: 2
|   |   |--- distancia >  1.50
|   |   |   |--- class: 0
```