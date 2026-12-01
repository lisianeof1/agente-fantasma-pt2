# Resumo dos resultados dos modelos

- Exemplos: 5000 | atributos numericos: 8 | particoes: 10 | semente: 42
- Exemplos por classe: {0: 1305 (26.1%), 1: 1113 (22.3%), 2: 1253 (25.1%), 3: 634 (12.7%), 4: 695 (13.9%)}
- Referencia (classe mais comum): 26.10%
- Referencia (formula do T1, fantasma ingenuo): 68.52%

## Arvore de decisao
- Melhor profundidade: 5 | acuracia de validacao 75.76% (desvio 2.38)
- Acuracia de treino na melhor profundidade: 75.76%
- Profundidade 1: treino 39.68% | validacao 39.68%
- Profundidade 15: treino 75.81% | validacao 75.34%

## k-NN
- Melhor k do grupo: 24 | acuracia 75.26% (desvio 2.44)
- Melhor k do scikit-learn: 25 | acuracia 75.36% (desvio 2.49)
- k = 1: 63.06% | k = 25: 75.16%
- Maior diferenca grupo x scikit-learn em um mesmo k: 1.42 p.p.

## Confusoes mais comuns (real -> previsto, quantidade)
- Arvore: [(0, 1, 302), (0, 2, 181), (3, 2, 169)]
- k-NN do grupo: [(0, 1, 274), (3, 2, 173), (0, 2, 173)]

## Atributos mais importantes na melhor arvore
- distancia: 40.8%
- tremendo: 25.0%
- acao_derrubar: 23.3%
- idade_crianca: 7.3%
- idade_idoso: 2.5%
- horario_madrugada: 1.0%
- sozinho: 0.1%
- idade_adulto: 0.0%

## Modelo escolhido para o agente: {'tipo': 'arvore', 'parametro': 5, 'acc_val': 0.7576}

## Arvore de profundidade 3
```
|--- distancia <= 0.50
|   |--- acao_derrubar <= 0.50
|   |   |--- idade_crianca <= 0.50
|   |   |   |--- class: 2
|   |   |--- idade_crianca >  0.50
|   |   |   |--- class: 4
|   |--- acao_derrubar >  0.50
|   |   |--- tremendo <= 0.50
|   |   |   |--- class: 3
|   |   |--- tremendo >  0.50
|   |   |   |--- class: 4
|--- distancia >  0.50
|   |--- tremendo <= 0.50
|   |   |--- acao_derrubar <= 0.50
|   |   |   |--- class: 0
|   |   |--- acao_derrubar >  0.50
|   |   |   |--- class: 1
|   |--- tremendo >  0.50
|   |   |--- distancia <= 1.50
|   |   |   |--- class: 2
|   |   |--- distancia >  1.50
|   |   |   |--- class: 0
```