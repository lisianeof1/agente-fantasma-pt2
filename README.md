# Agente Fantasma com Aprendizado

Trabalho 2 de Inteligência Artificial — UFSCar, 2026/2, Turma B

> **Estado deste README:** documento-base preparado a partir do plano do grupo e dos arquivos compartilhados. Os campos `TODO` devem ser atualizados pelo grupo com os resultados e arquivos finais antes da entrega.

## Integrantes e divisão de tarefas

| Integrante | Responsabilidade principal | Partes a completar |
|---|---|---|
| Juliana Andrade Buono | Ambiente, perfis, cenários e geração dos dados | `TODO: confirmar arquivos finais e resultados de validação do ambiente` |
| Lisiane de Oliveira Ferreira | Modelos de aprendizado, validação e análise | Árvore, k-NN, comparação, regras aprendidas e resultados abaixo |
| Vitória da Silva Costa | Política do agente e experimentos | Agente guloso, comparação dos três fantasmas e exemplo de execução |

**Repositório:** `TODO: adicionar URL do GitHub`

**Vídeo (se houver):** `TODO: adicionar link`

## Sobre o projeto

No Trabalho 1, o fantasma conhecia a fórmula do susto e planejava ações para fazer todos os moradores fugirem gastando energia. Neste trabalho, a casa, as ações, os custos e os cenários continuam como base, mas a reação de cada morador depende de um perfil escondido. O fantasma não observa esse perfil e aprende a estimar os pontos de susto a partir de exemplos anteriores.

O núcleo obrigatório do T2 contém um ambiente em Python com perfis e ruído, geração de dados, comparação entre árvore de decisão e k-NN e uma política gulosa que usa uma previsão de susto. A busca em largura de custo uniforme (BCU) do T1 e A* são extensões opcionais, caso o núcleo esteja funcionando e haja tempo.

### O que permanece do T1

- Casa representada como grafo de cômodos com conexões direcionadas.
- Energia inicial e máxima de 10; recarga de 5 no espelho.
- Ações e custos: mover (1), barulho (2), derrubar objeto (2), remover móvel (2), arrombar porta (6) e usar espelho (0).
- Susto limitado a 8 pontos; o morador começa a tremer em 4 e foge em 8.
- Cenários simples, desafiador e impossível.

### O que muda no T2

- Cada morador recebe um perfil escondido: normal, medroso, cético ou dorminhoco.
- Há 20% de chance de o resultado de uma ação variar em ±1 ponto, conforme as regras do ambiente.
- O agente não recebe o perfil como atributo. Ele prevê os pontos usando ação, distância, tremor, idade, se o morador está sozinho e horário.
- O agente guloso escolhe ações com base no susto previsto e no custo. O susto efetivo continua sendo calculado pelo simulador.

## Perfis e regra de susto

| Perfil | Efeito sobre os pontos-base do T1 |
|---|---|
| Normal | Mantém a regra do T1. |
| Medroso | Multiplica os pontos por 1,5 e arredonda para baixo. |
| Cético | Barulho rende no máximo 1 ponto; derrubar objeto segue a regra normal. |
| Dorminhoco | Só reage se a ação ocorrer no mesmo cômodo (distância 0). |

Depois do efeito do perfil, aplica-se o bônus de tremor definido no ambiente e, com probabilidade de 20%, o ruído de ±1. O resultado é limitado inferiormente a zero; o estado do morador é limitado a 8 pontos.

> **Importante sobre os dados:** a coluna `pontos` usa as classes `0`, `1`, `2`, `3` e `4`, em que `4` representa **4 ou mais** pontos recebidos naquela ação. O modelo, portanto, é um classificador; a classe `4` não representa necessariamente uma previsão numérica exata de quatro pontos.

## Fluxo do sistema

1. O ambiente sorteia moradores e perfis escondidos e aplica as regras e o ruído.
2. O gerador cria um histórico de aproximadamente 5.000 situações e resultados.
3. O módulo de aprendizado codifica os atributos e compara árvore de decisão e k-NN.
4. O agente usa um dos previsores (ingênuo, aprendiz ou oráculo) para estimar o susto ao escolher uma ação.
5. O simulador aplica o resultado real; o experimento compara taxa de sucesso e energia gasta.

## Dados de treinamento

Cada linha do CSV representa uma ação de susto aplicada a um morador. O perfil verdadeiro não é incluído como atributo.

| Coluna | Conteúdo | Valores esperados |
|---|---|---|
| `acao` | Tipo de ação | `barulho`, `derrubar` |
| `distancia` | Passagens entre o fantasma e o morador | inteiro de 0 a 2 |
| `tremendo` | Se o morador já tremia antes da ação | 0 ou 1 |
| `idade` | Faixa de idade | `crianca`, `adulto`, `idoso` |
| `sozinho` | Se está sozinho no cômodo | 0 ou 1 |
| `horario` | Horário da casa | `noite`, `madrugada` |
| `pontos` | Classe de pontos recebidos | 0, 1, 2, 3 ou 4 (4 significa 4+) |

O CSV oficial deve ficar em `dados/dados.csv`. O arquivo `src/dados_falso.csv`, gerado por `gerar_csv_falso.py`, serve para desenvolvimento e teste do fluxo; seus resultados não devem ser reportados como resultados do simulador oficial.

## Modelos de aprendizado — Lisiane

### Pré-processamento

- Ação, idade e horário são convertidos em atributos numéricos; a idade é codificada com one-hot encoding.
- O perfil não entra na matriz de atributos.
- O k-NN do grupo usa distância euclidiana após normalização min-max ajustada apenas no conjunto de treino.

### Árvore de decisão

A implementação usa `DecisionTreeClassifier` do scikit-learn. O código avalia profundidades máximas de 1 a 15 e registra acurácia de treino e validação. A profundidade escolhida e as regras finais devem ser preenchidas depois da avaliação:

- Melhor profundidade: `TODO`
- Acurácia média de validação: `TODO% ± TODO p.p.`
- Comentário sobre underfitting/overfitting: `TODO`
- Duas ou três regras interpretadas: `TODO`

### k-NN

O projeto contém uma implementação do k-NN feita pelo grupo e uma implementação do scikit-learn para conferência. São avaliados valores de `k` de 1 a 25. O k-NN do grupo usa voto majoritário e desempata pela classe cujo vizinho aparece primeiro na lista de proximidade.

- Melhor `k` do grupo: `TODO`
- Acurácia média de validação: `TODO% ± TODO p.p.`
- Melhor `k` do scikit-learn: `TODO`
- Maior diferença entre as implementações: `TODO p.p.`

### Validação e comparação

A comparação usa validação cruzada estratificada em 10 partições, com as mesmas partições para árvore e k-NN. O código registra acurácia média e desvio-padrão e calcula matrizes de confusão com previsões fora da partição de treino.

| Modelo | Melhor parâmetro | Acurácia média (%) | Desvio-padrão (p.p.) |
|---|---:|---:|---:|
| Árvore de decisão | `TODO` | `TODO` | `TODO` |
| k-NN do grupo | `TODO` | `TODO` | `TODO` |
| k-NN scikit-learn (conferência) | `TODO` | `TODO` | `TODO` |

**Matriz de confusão / classes mais confundidas:** `TODO: resumir os resultados de resultados/`.

**Limitação da avaliação:** os parâmetros são escolhidos com base nas mesmas partições usadas para reportar a validação cruzada. A acurácia reportada é útil para a comparação solicitada no trabalho, mas não é uma avaliação final independente em um conjunto de teste separado.

### Interface para o agente

`modelos.prever_susto(atributos)` recebe um dicionário com as chaves `acao`, `distancia`, `tremendo`, `idade`, `sozinho` e `horario`, e retorna uma classe inteira de 0 a 4. Os campos binários `tremendo` e `sozinho` aceitam 0/1 ou booleanos. Não passe o perfil verdadeiro para essa função.

Exemplo:

```python
situacao = {
    "acao": "derrubar",
    "distancia": 1,
    "tremendo": 0,
    "idade": "idoso",
    "sozinho": 1,
    "horario": "noite",
}
pontos_previstos = prever_susto(situacao)
```

`TODO Vitória: documentar onde a política chama `prever_susto`, como converte a classe 4 (4+) em utilidade e como o agente obtém distância, tremor, idade, companhia e horário.`

## Agente e experimento — Vitória

O experimento compara três previsores usando a mesma política gulosa de decisão:

1. **Ingênuo:** prevê o susto pela fórmula do T1, como se todos fossem normais.
2. **Aprendiz:** usa o modelo treinado com o histórico.
3. **Oráculo:** conhece o perfil verdadeiro e serve como limite superior de desempenho.

Conforme o plano do grupo, o experimento deve rodar pelo menos 200 casas sorteadas e medir taxa de sucesso e energia média gasta nas casas em que todos fogem. No cenário impossível, os três devem falhar.

| Fantasma | Taxa de sucesso (%) | Energia média gasta nas vitórias | Ações médias nas vitórias |
|---|---:|---:|---:|
| Ingênuo | `TODO` | `TODO` | `TODO` |
| Aprendiz | `TODO` | `TODO` | `TODO` |
| Oráculo | `TODO` | `TODO` | `TODO` |

**Resultado principal:** `TODO Vitória: resumir o que o aprendiz melhorou em relação ao ingênuo e a distância até o oráculo.`

**Exemplo de execução lado a lado:** `TODO: indicar cenário/semente e caminho do arquivo ou saída relevante.`

## Estrutura dos arquivos

A lista abaixo combina os arquivos compartilhados até agora com os módulos previstos no plano do grupo. Confirmem os nomes e a localização no clone antes da entrega.

```text
.
├── README.md
├── requirements.txt
├── dados/
│   └── dados.csv                 # conjunto oficial; não incluir perfil
├── src/
│   ├── ambiente.py               # regras, perfis e ruído
│   ├── cenarios.py               # casas e sorteio de moradores (previsto no plano)
│   ├── gerar_dados.py            # gera o CSV oficial
│   ├── gerar_csv_falso.py        # dados sintéticos para teste do pipeline
│   ├── verificar_csv.py          # valida contrato do CSV
│   ├── modelos.py                # modelos, validação e prever_susto
│   ├── avaliar_modelos.py        # tabelas, gráficos e regras da árvore
│   ├── agente.py                 # política gulosa (previsto no plano)
│   └── experimento.py            # comparação dos três fantasmas (previsto no plano)
├── testes/
│   ├── testes_ambiente.py
│   └── testes_modelos.py
└── resultados/                   # saídas locais da avaliação; confirmar política de versionamento
```

## Instalação e execução

Requer Python e as bibliotecas listadas em `requirements.txt` (`scikit-learn`, `pandas`, `numpy` e `matplotlib`). A partir da raiz do repositório, no Windows/PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

New-Item -ItemType Directory -Force dados
python src/gerar_dados.py 5000 42 dados/dados.csv
python src/verificar_csv.py dados/dados.csv
python src/avaliar_modelos.py
python testes/testes_ambiente.py
python testes/testes_modelos.py
```

Para testar somente o pipeline com dados artificiais:

```powershell
python src/gerar_csv_falso.py 5000 123
python src/avaliar_modelos.py src/dados_falso.csv resultados/falso
```

Não use os resultados de `resultados/falso` no relatório do experimento oficial. Rode a avaliação sem argumentos depois que o CSV oficial estiver em `dados/dados.csv`; assim o script usa o caminho padrão e salva `resultados/modelo_escolhido.json` para `prever_susto`.

**TODO:** adicionar os comandos finais para executar o agente e o experimento quando Vitória concluir esses arquivos.

## Testes e resultados gerados

Os testes cobrem regras do ambiente, codificação, normalização, votação do k-NN, validação cruzada e formato/velocidade de `prever_susto`. Execute-os a partir da raiz do repositório com os comandos acima. Antes de entregar, confirmem no terminal que os testes passaram usando os dados finais.

A avaliação dos modelos pode gerar:

- `arvore_profundidade.csv` e `arvore_profundidade.png`
- `knn_k.csv` e `knn_k.png`
- `comparacao_modelos.csv`
- matrizes de confusão em CSV e PNG
- regras da árvore em texto e imagem
- `modelo_escolhido.json` e `resumo.md`

`TODO: confirmar se resultados/ será versionada ou se as figuras/tabelas finais serão anexadas ao relatório separadamente.`

## Limitações e próximos passos

- Os resultados dependem da distribuição de perfis e do ruído definida pelo simulador.
- A classe final 4 agrupa resultados de 4 pontos ou mais.
- O aprendiz estima a classe de susto a partir dos atributos visíveis; não observa o perfil.
- A política gulosa não garante o menor custo. A busca BCU/A* é opcional e só deve ser acrescentada se o núcleo estiver pronto.
- `TODO: Vitória e Juliana devem adicionar limitações observadas nos experimentos e ideias de trabalho futuro.`

## Créditos e referências

- Trabalho 1 do grupo: Agente Fantasma (regras e cenários de referência).
- Russell, S. J.; Norvig, P. *Artificial Intelligence: A Modern Approach*. 2ª ed., 2003.
- Naldi, M. C. Notas de aula de Inteligência Artificial, UFSCar, 2026.
- Pedregosa, F. et al. “Scikit-learn: Machine Learning in Python.” *Journal of Machine Learning Research*, 12, 2825–2830, 2011.

`TODO: adicionar referências adicionais efetivamente usadas e revisar os dados bibliográficos antes da entrega.`
