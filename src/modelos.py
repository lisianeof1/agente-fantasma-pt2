"""
modelos.py - Aprendizado do Agente Fantasma (T2).  Responsavel: Lisiane.

O que este arquivo oferece:
  - carregar_dados / codificar_*   : le o dados.csv e transforma tudo em numeros
  - Normalizador                   : normalizacao min-max (usada no k-NN)
  - KNNGrupo                       : k-NN implementado pelo grupo
  - validar_arvore / validar_knn   : validacao cruzada estratificada (10 particoes)
  - prever_susto(atributos)        : funcao que a Vitoria usa no agente (aprendiz)

O perfil do morador NAO e atributo: e justamente o que o agente nao conhece.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent.parent
PASTA_RESULTADOS = RAIZ / "resultados"
ARQUIVO_MODELO = PASTA_RESULTADOS / "modelo_escolhido.json"

SEMENTE = 42          # mesma semente em tudo -> resultados reproduziveis
PARTICOES = 10        # validacao cruzada de 10 particoes
ALCANCE = 2           # alem de 2 passagens o susto nao chega (regra do T1)

ACOES = ("barulho", "derrubar")
IDADES = ("crianca", "adulto", "idoso")
HORARIOS = ("noite", "madrugada")
CAMPOS = ["acao", "distancia", "tremendo", "idade", "sozinho", "horario"]
ROTULO = "pontos"
CLASSES = np.array([0, 1, 2, 3, 4])      # 4 significa "4 ou mais"

# Nome de cada coluna numerica depois da codificacao (nessa ordem)
NOMES_ATRIBUTOS = [
    "acao_derrubar",      # 0 = barulho, 1 = derrubar
    "distancia",          # 0, 1 ou 2
    "tremendo",           # 0 ou 1
    "idade_crianca",      # one-hot da idade
    "idade_adulto",
    "idade_idoso",
    "sozinho",            # 0 ou 1
    "horario_madrugada",  # 0 = noite, 1 = madrugada
]


# ---------------------------------------------------------------------------
# 1) Leitura e codificacao dos dados
# ---------------------------------------------------------------------------
def achar_csv():
    """Procura o dados.csv real nos lugares onde ele costuma ficar."""
    candidatos = [RAIZ / "dados.csv", RAIZ / "src" / "dados.csv", RAIZ / "dados" / "dados.csv"]
    for c in candidatos:
        if c.exists():
            return c
    raise FileNotFoundError("dados.csv nao encontrado em: " + ", ".join(str(c) for c in candidatos))


def _como_01(valor, nome):
    """Aceita True/False, 0/1 (ou '0'/'1') e devolve 0 ou 1."""
    if valor in (0, 1, True, False, "0", "1"):
        return int(valor)
    raise ValueError(f"'{nome}' deve ser 0 ou 1 (recebido: {valor!r})")


def codificar_atributos(atributos):
    """
    Transforma UMA situacao (dict) em um vetor de numeros.

    atributos = {"acao": "derrubar", "distancia": 1, "tremendo": 0,
                 "idade": "idoso", "sozinho": 1, "horario": "noite"}
    """
    faltando = [c for c in CAMPOS if c not in atributos]
    if faltando:
        raise ValueError(f"faltam atributos: {faltando}")
    acao, idade, horario = atributos["acao"], atributos["idade"], atributos["horario"]
    if acao not in ACOES:
        raise ValueError(f"acao invalida: {acao!r} (use {ACOES})")
    if idade not in IDADES:
        raise ValueError(f"idade invalida: {idade!r} (use {IDADES})")
    if horario not in HORARIOS:
        raise ValueError(f"horario invalido: {horario!r} (use {HORARIOS})")
    distancia = atributos["distancia"]
    if int(distancia) != distancia or distancia < 0:
        raise ValueError(f"distancia deve ser inteiro >= 0 (recebido: {distancia!r})")

    return [
        1.0 if acao == "derrubar" else 0.0,
        float(distancia),
        float(_como_01(atributos["tremendo"], "tremendo")),
        1.0 if idade == "crianca" else 0.0,
        1.0 if idade == "adulto" else 0.0,
        1.0 if idade == "idoso" else 0.0,
        float(_como_01(atributos["sozinho"], "sozinho")),
        1.0 if horario == "madrugada" else 0.0,
    ]


def codificar_dataframe(df):
    """Mesma codificacao, para o CSV inteiro de uma vez. Devolve matriz X (n x 8)."""
    for coluna, validos in (("acao", ACOES), ("idade", IDADES), ("horario", HORARIOS)):
        fora = set(df[coluna].unique()) - set(validos)
        if fora:
            raise ValueError(f"coluna '{coluna}' tem valores inesperados: {fora}")
    X = np.column_stack([
        df["acao"] == "derrubar",
        df["distancia"],
        df["tremendo"],
        df["idade"] == "crianca",
        df["idade"] == "adulto",
        df["idade"] == "idoso",
        df["sozinho"],
        df["horario"] == "madrugada",
    ])
    return X.astype(float)


def carregar_dados(caminho=None):
    """Le o CSV e devolve (X, y, df). X = atributos numericos, y = pontos (0 a 4)."""
    caminho = Path(caminho) if caminho else achar_csv()
    df = pd.read_csv(caminho)
    esperado = CAMPOS + [ROTULO]
    if list(df.columns) != esperado:
        raise ValueError(f"colunas esperadas {esperado}, encontradas {list(df.columns)}")
    if df.isnull().any().any():
        raise ValueError("o CSV tem valores vazios")
    return codificar_dataframe(df), df[ROTULO].to_numpy(), df


# ---------------------------------------------------------------------------
# 2) Normalizacao (min-max) e k-NN feito a mao
# ---------------------------------------------------------------------------
class Normalizador:
    """Leva cada coluna para o intervalo [0, 1]. Aprende min/max SO no treino."""

    def fit(self, X):
        self.minimo = X.min(axis=0)
        amplitude = X.max(axis=0) - self.minimo
        self.amplitude = np.where(amplitude == 0, 1.0, amplitude)   # evita dividir por 0
        return self

    def transform(self, X):
        return (X - self.minimo) / self.amplitude


def votar(rotulos_vizinhos, k, classes=CLASSES):
    """
    Voto da maioria entre os k primeiros vizinhos (ja ordenados do mais perto
    para o mais longe). Desempate: ganha a classe cujo vizinho esta MAIS PERTO.
    rotulos_vizinhos: matriz (n_amostras x kmax) com o rotulo de cada vizinho.
    """
    viz = rotulos_vizinhos[:, :k]
    mask = viz[:, :, None] == classes[None, None, :]          # (n, k, classes)
    contagem = mask.sum(axis=1)                               # votos por classe
    primeiro = np.where(mask.any(axis=1), mask.argmax(axis=1), k)   # posicao do 1o voto
    pontuacao = contagem - primeiro / (k + 1)                 # desempate pela proximidade
    return classes[pontuacao.argmax(axis=1)]


class KNNGrupo:
    """k-NN implementado pelo grupo: distancia euclidiana + voto da maioria."""

    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.normalizador = Normalizador().fit(X)
        self.X = self.normalizador.transform(X)
        self.y = np.asarray(y)
        return self

    def vizinhos(self, X, kmax):
        """Rotulos dos kmax vizinhos mais proximos de cada linha de X (ordenados)."""
        Xn = self.normalizador.transform(X)
        saida = np.empty((len(Xn), kmax), dtype=self.y.dtype)
        for ini in range(0, len(Xn), 100):                    # em blocos, para economizar memoria
            bloco = Xn[ini:ini + 100]
            dist = np.sqrt(((bloco[:, None, :] - self.X[None, :, :]) ** 2).sum(axis=2))
            ordem = np.argsort(dist, axis=1, kind="stable")[:, :kmax]
            saida[ini:ini + 100] = self.y[ordem]
        return saida

    def predict(self, X, k=None):
        k = k or self.k
        return votar(self.vizinhos(X, k), k)


# ---------------------------------------------------------------------------
# 3) Validacao cruzada estratificada (10 particoes)
# ---------------------------------------------------------------------------
def particoes(y, n=PARTICOES, semente=SEMENTE):
    """As MESMAS particoes sao usadas para arvore e k-NN (comparacao justa)."""
    return list(StratifiedKFold(n_splits=n, shuffle=True, random_state=semente)
                .split(np.zeros(len(y)), y))


def validar_arvore(X, y, profundidades=range(1, 16)):
    """Acuracia de treino e de validacao para cada profundidade maxima."""
    folds = particoes(y)
    linhas = []
    for prof in profundidades:
        treino, valid = [], []
        for ind_tr, ind_va in folds:
            arv = DecisionTreeClassifier(max_depth=prof, random_state=SEMENTE)
            arv.fit(X[ind_tr], y[ind_tr])
            treino.append(arv.score(X[ind_tr], y[ind_tr]))
            valid.append(arv.score(X[ind_va], y[ind_va]))
        linhas.append({"profundidade": prof,
                       "acc_treino": np.mean(treino), "desvio_treino": np.std(treino),
                       "acc_val": np.mean(valid), "desvio_val": np.std(valid)})
    return pd.DataFrame(linhas)


def validar_knn(X, y, ks=range(1, 26), implementacao="grupo"):
    """Acuracia de validacao para cada k. implementacao: 'grupo' ou 'sklearn'."""
    ks = list(ks)
    folds = particoes(y)
    acertos = {k: [] for k in ks}
    for ind_tr, ind_va in folds:
        if implementacao == "grupo":
            modelo = KNNGrupo().fit(X[ind_tr], y[ind_tr])
            viz = modelo.vizinhos(X[ind_va], max(ks))         # calcula as distancias UMA vez
            for k in ks:
                acertos[k].append(np.mean(votar(viz, k) == y[ind_va]))
        else:
            for k in ks:
                modelo = make_pipeline(MinMaxScaler(), KNeighborsClassifier(n_neighbors=k))
                modelo.fit(X[ind_tr], y[ind_tr])
                acertos[k].append(modelo.score(X[ind_va], y[ind_va]))
    return pd.DataFrame({"k": ks,
                         "acc_val": [np.mean(acertos[k]) for k in ks],
                         "desvio_val": [np.std(acertos[k]) for k in ks]})


def previsoes_cv(X, y, modelo, parametro):
    """
    Previsao de cada exemplo feita por um modelo que NAO o viu no treino
    (usada na matriz de confusao). modelo: 'arvore', 'knn_grupo' ou 'knn_sklearn'.
    """
    pred = np.empty_like(y)
    for ind_tr, ind_va in particoes(y):
        if modelo == "arvore":
            m = DecisionTreeClassifier(max_depth=parametro, random_state=SEMENTE).fit(X[ind_tr], y[ind_tr])
        elif modelo == "knn_grupo":
            m = KNNGrupo(parametro).fit(X[ind_tr], y[ind_tr])
        else:
            m = make_pipeline(MinMaxScaler(), KNeighborsClassifier(n_neighbors=parametro)).fit(X[ind_tr], y[ind_tr])
        pred[ind_va] = m.predict(X[ind_va])
    return pred


def melhor_parametro(tabela, coluna):
    """Parametro com a maior acuracia media de validacao (empate: o mais simples/menor)."""
    return int(tabela.loc[tabela["acc_val"].idxmax(), coluna])


# ---------------------------------------------------------------------------
# 4) Modelo final e prever_susto(atributos)  <- usado pela Vitoria
# ---------------------------------------------------------------------------
def treinar_modelo(X, y, tipo, parametro):
    """Treina o modelo final com TODOS os dados."""
    if tipo == "arvore":
        return DecisionTreeClassifier(max_depth=parametro, random_state=SEMENTE).fit(X, y)
    return KNNGrupo(parametro).fit(X, y)


def escolher_modelo(X, y):
    """Compara a melhor arvore com o melhor k-NN e devolve o vencedor (empate: arvore)."""
    arv = validar_arvore(X, y)
    knn = validar_knn(X, y)
    p_arv, p_knn = melhor_parametro(arv, "profundidade"), melhor_parametro(knn, "k")
    a_arv = float(arv["acc_val"].max())
    a_knn = float(knn["acc_val"].max())
    if a_knn > a_arv:
        return {"tipo": "knn", "parametro": p_knn, "acc_val": a_knn}
    return {"tipo": "arvore", "parametro": p_arv, "acc_val": a_arv}


def salvar_modelo_escolhido(escolha):
    PASTA_RESULTADOS.mkdir(exist_ok=True)
    ARQUIVO_MODELO.write_text(json.dumps(escolha, indent=2), encoding="utf-8")


_TABELA = {}   # cache: situacao -> pontos previstos
_CAMINHO_DADOS = None   # None = usa o dados.csv real


def definir_dados(caminho):
    """Faz prever_susto usar outro CSV (ex.: o falso, nos testes). None volta ao dados.csv real."""
    global _CAMINHO_DADOS
    _CAMINHO_DADOS = caminho
    _TABELA.clear()


def _montar_tabela():
    """
    Treina o modelo escolhido e preve TODAS as situacoes possiveis de uma vez
    (so existem 2 x 3 x 2 x 3 x 2 x 2 = 144). Depois, prever_susto e so uma consulta
    a um dicionario: rapido, e o agente pode chamar milhares de vezes.
    """
    X, y, _ = carregar_dados(_CAMINHO_DADOS)
    if _CAMINHO_DADOS is None and ARQUIVO_MODELO.exists():
        escolha = json.loads(ARQUIVO_MODELO.read_text(encoding="utf-8"))
    else:
        escolha = escolher_modelo(X, y)          # mais lento, mas so na primeira vez
    modelo = treinar_modelo(X, y, escolha["tipo"], escolha["parametro"])

    situacoes = [(a, d, t, i, s, h)
                 for a in ACOES for d in range(ALCANCE + 1) for t in (0, 1)
                 for i in IDADES for s in (0, 1) for h in HORARIOS]
    matriz = np.array([codificar_atributos(dict(zip(CAMPOS, sit))) for sit in situacoes])
    for sit, previsto in zip(situacoes, modelo.predict(matriz)):
        _TABELA[sit] = int(previsto)


def prever_susto(atributos):
    """
    Preve quantos pontos de susto um morador vai receber (0 a 4; 4 = "4 ou mais").

    atributos: dict com as chaves acao, distancia, tremendo, idade, sozinho, horario
               (mesmos valores do dados.csv; tremendo e sozinho aceitam bool ou 0/1).
    Fora do alcance do susto (distancia > 2) devolve 0, como a regra do T1.
    """
    codificar_atributos(atributos)               # so para validar (levanta ValueError)
    if atributos["distancia"] > ALCANCE:
        return 0
    if not _TABELA:
        _montar_tabela()
    chave = (atributos["acao"], int(atributos["distancia"]),
             _como_01(atributos["tremendo"], "tremendo"), atributos["idade"],
             _como_01(atributos["sozinho"], "sozinho"), atributos["horario"])
    return _TABELA[chave]