# Agente Fantasma com Aprendizado

**Trabalho 2 de Inteligência Artificial — UFSCar, 2026/2, Turma B**

## Sobre o projeto

O Agente Fantasma é um agente que precisa assustar todos os moradores de uma casa assombrada até que eles fujam, gastando o mínimo possível de energia. A casa é representada por um grafo de cômodos com passagens direcionadas, objetos derrubáveis, portas trancadas, móveis bloqueadores e espelhos que recuperam energia.

Neste trabalho, o fantasma não conhece o perfil dos moradores nem sabe exatamente quanto cada ação vai assustá-los. Cada morador possui um perfil escondido — normal, medroso, cético ou dorminhoco — e o resultado das ações pode sofrer uma variação aleatória. Para estimar o susto, o projeto utiliza aprendizado supervisionado a partir de um histórico de situações gerado pelo simulador.

O projeto foi desenvolvido em Python. Foram implementados e comparados uma árvore de decisão e um k-NN, além de um agente guloso que utiliza previsões de susto para escolher suas ações.

## Funcionalidades

- Simulação da casa, dos moradores, das ações e dos custos de energia.
- Sorteio de perfis escondidos a partir de atributos visíveis dos moradores.
- Aplicação de ruído nos resultados das ações de susto.
- Geração de um conjunto de dados com 5.000 exemplos.
- Treinamento e avaliação de uma árvore de decisão e de um k-NN implementado pelo grupo.
- Comparação dos modelos por validação cruzada estratificada, acurácia e matrizes de confusão.
- Integração do melhor modelo à política gulosa do agente.
- Experimento comparando três previsores: ingênuo, aprendiz e oráculo.

## Regras principais do ambiente

O fantasma começa com 10 unidades de energia, que também é o limite máximo. As ações possuem os seguintes custos:

| Ação | Custo | Efeito |
|---|---:|---|
| Mover | 1 | Vai para um cômodo vizinho por uma passagem livre. |
| Fazer barulho | 2 | Assusta os moradores ao alcance. |
| Derrubar objeto | 2 | Assusta os moradores ao alcance e pode abrir uma porta ligada ao objeto. |
| Remover móvel | 2 | Libera uma passagem bloqueada. |
| Arrombar porta | 6 | Abre uma porta trancada. |
| Usar espelho | 0 | Recupera 5 unidades de energia, sem ultrapassar 10. |

Cada morador começa com 0 pontos de susto, começa a tremer ao atingir 4 e foge ao atingir 8. Moradores que já fugiram não recebem novos pontos.

Os perfis alteram a reação aos sustos:

| Perfil | Efeito |
|---|---|
| Normal | Segue os pontos calculados pela regra-base. |
| Medroso | Multiplica os pontos-base por 1,5, arredondando para baixo. |
| Cético | Fazer barulho rende no máximo 1 ponto; derrubar objetos segue a regra normal. |
| Dorminhoco | Só reage a ações realizadas no mesmo cômodo. |

Depois da aplicação do perfil e do bônus de tremor, há 20% de chance de o resultado variar em 1 ponto para mais ou para menos. O resultado não pode ser negativo e o total de susto do morador não ultrapassa 8.

O perfil é sorteado quando o cenário é criado e permanece escondido do agente. O modelo recebe apenas os atributos que o fantasma consegue observar: ação, distância, estado de tremor, idade, se o morador está sozinho e horário.

## Organização do projeto

```text
.
├── README.md
├── requirements.txt
├── dados/
│   └── dados.csv
├── resultados/
│   ├── arvore_profundidade.csv
│   ├── arvore_profundidade.png
│   ├── knn_k.csv
│   ├── knn_k.png
│   ├── comparacao_modelos.csv
│   ├── matrizes_confusao.png
│   ├── matriz_confusao_arvore.csv
│   ├── matriz_confusao_knn.csv
│   ├── regras_arvore.txt
│   ├── regras_arvore_prof3.txt
│   ├── regras_arvore_prof3.png
│   ├── modelo_escolhido.json
│   └── experimento/
├── src/
│   ├── ambiente.py
│   ├── gerar_dados.py
│   ├── verificar_csv.py
│   ├── modelos.py
│   ├── avaliar_modelos.py
│   ├── agente.py
│   ├── experimento.py
│   ├── gerar_csv_falso.py
│   └── dados_falso.csv
└── testes/
    ├── testes_ambiente.py
    └── testes_modelos.py
```

## Requisitos

- Python 3.10 ou superior.
- Bibliotecas Python listadas em `requirements.txt`:
  - `scikit-learn`
  - `pandas`
  - `numpy`
  - `matplotlib`

## Instalação

Clone ou baixe o repositório e abra um terminal na pasta principal do projeto. Crie e ative um ambiente virtual.

**Windows (PowerShell):**

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**Linux ou macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

Os comandos seguintes devem ser executados a partir da pasta principal do repositório.

## Como executar

O repositório já contém o conjunto oficial em `dados/dados.csv`. Portanto, é possível seguir diretamente para a verificação e avaliação dos modelos.

### 1. Gerar os dados novamente (opcional)

Para gerar 5.000 exemplos com a semente 42 e salvar no caminho utilizado pelo restante do projeto:

```bash
python src/gerar_dados.py 5000 42 dados/dados.csv
```

O comando segue o formato:

```bash
python src/gerar_dados.py <quantidade_de_exemplos> <semente> <arquivo_de_saida>
```

A coluna `perfil` não é incluída no CSV, pois representa uma informação escondida do agente.

### 2. Verificar o conjunto de dados

```bash
python src/verificar_csv.py dados/dados.csv
```

O script verifica as colunas, os valores permitidos e a presença de valores vazios. O arquivo oficial deve conter as colunas `acao`, `distancia`, `tremendo`, `idade`, `sozinho`, `horario` e `pontos`.

### 3. Avaliar os modelos

```bash
python src/avaliar_modelos.py
```

O script executa a validação cruzada estratificada com 10 partições, testa profundidades de 1 a 15 para a árvore e valores de `k` de 1 a 25 para o k-NN. Ao final, gera gráficos, tabelas, matrizes de confusão e regras da árvore na pasta `resultados/`. Também salva em `resultados/modelo_escolhido.json` o modelo com melhor resultado entre a árvore e o k-NN do grupo.

Essa etapa deve ser executada antes do experimento para garantir que o agente utilize o modelo selecionado a partir dos dados oficiais.

### 4. Executar o agente

```bash
python src/agente.py
```

Esse comando executa uma verificação dos cenários com todos os moradores no perfil normal e sem ruído, comparando o comportamento com os resultados esperados do Trabalho 1: sucesso com custo 8 no cenário simples, sucesso com custo 14 no desafiador e fracasso no impossível.

### 5. Executar o experimento dos três fantasmas

```bash
python src/experimento.py
```

Por padrão, o experimento executa 200 casas sorteadas, com semente 42, divididas igualmente entre os cenários simples e desafiador. Os três previsores são executados nas mesmas casas:

1. **Ingênuo:** utiliza a fórmula do Trabalho 1, considerando todos os moradores como normais.
2. **Aprendiz:** utiliza o modelo selecionado na etapa de avaliação.
3. **Oráculo:** conhece o perfil verdadeiro de cada morador, mas não prevê o ruído aleatório.

Também é possível definir a quantidade de casas e a semente:

```bash
python src/experimento.py 400 7
```

Os resultados são salvos em `resultados/experimento/`, incluindo a tabela comparativa, o gráfico, os dados por casa, um exemplo de execução e um resumo em Markdown.

## Como testar

Os testes automatizados foram implementados como scripts Python e não exigem o uso do `pytest`. Execute-os a partir da pasta principal do projeto:

```bash
python testes/testes_ambiente.py
python testes/testes_modelos.py
```

O primeiro script verifica as regras do ambiente, incluindo custos, portas, móveis, espelhos, perfis, ruído e cenário impossível. O segundo verifica a codificação dos atributos, a normalização, a votação do k-NN, a validação cruzada e a função `prever_susto`.

Na execução de referência deste projeto, todos os testes passaram: **10 testes do ambiente e 22 testes dos modelos**.

## Resultados de referência

Com o conjunto oficial de 5.000 exemplos, a avaliação dos modelos apresentou os seguintes resultados:

| Modelo | Melhor parâmetro | Acurácia média | Desvio padrão |
|---|---:|---:|---:|
| Árvore de decisão | Profundidade 5 | 75,76% | 2,38 p.p. |
| k-NN do grupo | k = 24 | 75,26% | 2,44 p.p. |
| k-NN do scikit-learn (conferência) | k = 23 | 75,38% | 2,46 p.p. |

A árvore de decisão foi selecionada para o agente. Como referências, prever sempre a classe mais frequente alcançou 26,10% de acurácia, enquanto a fórmula do Trabalho 1 alcançou 68,52%.

No experimento com 200 casas e semente 42, os três fantasmas tiveram taxa de sucesso de 88%. O acerto das previsões de susto foi de 61,9% para o ingênuo, 76,6% para o aprendiz e 75,1% para o oráculo. A energia média gasta nas casas com sucesso foi de 10,30, 10,35 e 10,34, respectivamente. Os três também falharam no cenário impossível, como esperado.

Esses resultados são reproduzíveis com os comandos de avaliação e experimento apresentados acima. Alterações no conjunto de dados, na semente ou nas regras do simulador podem produzir valores diferentes.

## Observações sobre os dados sintéticos

Para testar o fluxo de aprendizado sem gerar novamente os dados do simulador, existe um gerador simplificado:

```bash
python src/gerar_csv_falso.py 5000 123
python src/avaliar_modelos.py src/dados_falso.csv resultados/falso
```

Esse comando cria `src/dados_falso.csv` e salva a avaliação em `resultados/falso/`. Esses dados são destinados a testes de desenvolvimento e **não devem ser usados como resultados oficiais do projeto**, pois não são gerados pelo ambiente principal.

## Integrantes

- **Juliana Andrade Buono:** implementação do ambiente, perfis escondidos, ruído, cenários e geração dos dados.
- **Lisiane de Oliveira Ferreira:** implementação e avaliação dos modelos de aprendizado, validação cruzada, análise dos resultados e extração das regras da árvore.
- **Vitória da Silva Costa:** política de decisão do agente, integração dos previsores e experimento dos três fantasmas.

## Referências

- Trabalho 1 do grupo: *Agente Fantasma*. UFSCar, 2026.
- RUSSELL, S. J.; NORVIG, P. *Artificial Intelligence: A Modern Approach*. 2. ed. Upper Saddle River: Prentice Hall, 2003.
- NALDI, M. C. Notas de aula de Inteligência Artificial: Aulas 8 a 11. UFSCar, 2026.
- PEDREGOSA, F. et al. Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, v. 12, p. 2825–2830, 2011.
