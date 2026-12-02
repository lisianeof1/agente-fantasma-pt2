# Resumo do experimento dos três fantasmas

- Casas: 200 (metade simples, metade desafiador) | semente: 42

| Fantasma | Sucesso (%) | Energia média | Ações médias | Acerto da previsão (%) | Erro médio (pontos) |
|---|---:|---:|---:|---:|---:|
| Ingênuo | 88.0 | 10.3 | 7.11 | 61.9 | 0.39 |
| Aprendiz | 88.0 | 10.35 | 7.14 | 76.6 | 0.24 |
| Oráculo | 88.0 | 10.34 | 7.14 | 75.1 | 0.25 |

Acerto da previsão: em cada susto executado, para cada morador ao alcance, se o susto
previsto foi igual ao real (classes 0 a 4, 4 = 4 ou mais).

## Por cenário (sucesso %, energia média)
- simples, Ingênuo: 91.0%, 7.21
- simples, Aprendiz: 91.0%, 7.21
- simples, Oráculo: 91.0%, 7.21
- desafiador, Ingênuo: 85.0%, 13.60
- desafiador, Aprendiz: 85.0%, 13.72
- desafiador, Oráculo: 85.0%, 13.69

## Aprendiz × ingênuo, casa a casa
- Casas em que os dois tiveram sucesso: 176
- Economia média do aprendiz nessas casas: -0.06 de energia
- Aprendiz gastou menos em 0 e mais em 5
- Só o aprendiz teve sucesso: 0 | só o ingênuo: 0

## Cenário impossível
- Ingênuo: falhou
- Aprendiz: falhou
- Oráculo: falhou

Exemplo de execução: casa 199 (exemplo_execucao.txt)