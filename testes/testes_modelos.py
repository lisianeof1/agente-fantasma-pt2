"""
testes_modelos.py - Testes dos modelos de aprendizado (Lisiane).

Uso (a partir da raiz do repositorio):
    python testes/testes_modelos.py

Usa o dados.csv real; se ele nao existir, usa src/dados_falso.csv.
"""

import sys
import time
import pathlib

import numpy as np
import pandas as pd

RAIZ = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import modelos as M
from sklearn.neighbors import KNeighborsClassifier

FALSO = RAIZ / "src" / "dados_falso.csv"


def caminho_dados():
    """CSV real, se existir; senao o falso."""
    try:
        M.achar_csv()
        return None                  # None = usa o dados.csv real
    except FileNotFoundError:
        return FALSO


def dados():
    return M.carregar_dados(caminho_dados())


SITUACAO = {"acao": "derrubar", "distancia": 1, "tremendo": 0,
            "idade": "idoso", "sozinho": 1, "horario": "noite"}


# ---------------------------------------------------------------- codificacao
def teste_codificar_atributos():
    esperado = [1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0]   # ver M.NOMES_ATRIBUTOS
    assert M.codificar_atributos(SITUACAO) == esperado
    outro = dict(SITUACAO, acao="barulho", idade="crianca", horario="madrugada", tremendo=1, distancia=0)
    assert M.codificar_atributos(outro) == [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]


def teste_codificar_aceita_bool():
    assert M.codificar_atributos(dict(SITUACAO, tremendo=True, sozinho=False)) == \
           M.codificar_atributos(dict(SITUACAO, tremendo=1, sozinho=0))


def teste_codificar_rejeita_valores_invalidos():
    for ruim in (dict(SITUACAO, acao="gritar"), dict(SITUACAO, idade="jovem"),
                 dict(SITUACAO, horario="tarde"), dict(SITUACAO, tremendo=2),
                 dict(SITUACAO, distancia=-1)):
        try:
            M.codificar_atributos(ruim)
        except ValueError:
            continue
        raise AssertionError(f"deveria rejeitar {ruim}")
    faltando = {k: v for k, v in SITUACAO.items() if k != "idade"}
    try:
        M.codificar_atributos(faltando)
    except ValueError:
        return
    raise AssertionError("deveria rejeitar atributo faltando")


def teste_csv_e_dict_codificam_igual():
    X, y, df = dados()
    for i in range(0, len(df), 97):
        linha = df.iloc[i]
        assert M.codificar_atributos({c: linha[c] for c in M.CAMPOS}) == list(X[i]), i


def teste_carregar_dados_formato():
    X, y, df = dados()
    assert X.shape == (len(df), len(M.NOMES_ATRIBUTOS))
    assert not np.isnan(X).any()
    assert set(np.unique(y)) <= {0, 1, 2, 3, 4}
    assert "perfil" not in df.columns            # o perfil e escondido


# -------------------------------------------------------------- normalizacao
def teste_normalizador_aprende_so_no_treino():
    treino = np.array([[0.0, 10.0], [2.0, 20.0]])
    teste = np.array([[1.0, 30.0]])
    norm = M.Normalizador().fit(treino)
    assert np.allclose(norm.transform(treino), [[0, 0], [1, 1]])
    assert np.allclose(norm.transform(teste), [[0.5, 2.0]])   # usa min/max do treino


def teste_normalizador_coluna_constante():
    norm = M.Normalizador().fit(np.array([[5.0, 1.0], [5.0, 3.0]]))
    assert not np.isnan(norm.transform(np.array([[5.0, 2.0]]))).any()


# ----------------------------------------------------------------------- k-NN
def teste_votar_maioria():
    viz = np.array([[1, 1, 0, 2, 1]])
    assert M.votar(viz, 5)[0] == 1


def teste_votar_desempate_pelo_mais_proximo():
    # k=2: um voto para a classe 3 (mais perto) e um para a 1 -> ganha a 3
    assert M.votar(np.array([[3, 1, 1, 1]]), 2)[0] == 3
    assert M.votar(np.array([[1, 3, 3, 3]]), 2)[0] == 1
    # k=4: 2 votos para cada; a classe 2 tem o vizinho mais perto
    assert M.votar(np.array([[2, 0, 0, 2]]), 4)[0] == 2


def _dados_continuos(n=300, semente=0):
    rng = np.random.default_rng(semente)
    X = rng.random((n, 4))
    y = (X[:, 0] + 0.3 * rng.standard_normal(n) > 0.5).astype(int)     # so 2 classes
    return X, y


def teste_knn_igual_sklearn_sem_empates():
    """Dados continuos (sem distancias iguais) + 2 classes + k impar (sem empate de voto):
    o k-NN do grupo tem que dar EXATAMENTE as mesmas previsoes do scikit-learn."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import MinMaxScaler
    X, y = _dados_continuos()
    Xtr, ytr, Xte = X[:240], y[:240], X[240:]
    for k in (1, 3, 5, 7, 15):
        meu = M.KNNGrupo(k).fit(Xtr, ytr).predict(Xte, k)
        sk = make_pipeline(MinMaxScaler(), KNeighborsClassifier(n_neighbors=k)).fit(Xtr, ytr).predict(Xte)
        assert (meu == sk).all(), f"k={k}: {np.sum(meu != sk)} previsoes diferentes"


def teste_knn_k1_decora_o_treino():
    X, y = _dados_continuos()
    previsto = M.KNNGrupo(1).fit(X, y).predict(X, 1)
    assert (previsto == y).all()


def teste_knn_ordena_vizinhos_por_distancia():
    Xtr = np.array([[0.0], [1.0], [10.0]])
    ytr = np.array([0, 1, 2])
    viz = M.KNNGrupo().fit(Xtr, ytr).vizinhos(np.array([[0.8]]), 3)
    assert list(viz[0]) == [1, 0, 2]             # 1.0 esta mais perto de 0.8, depois 0.0, depois 10.0


# --------------------------------------------------- recupera regra conhecida
def _dados_regra_conhecida(n=3000, semente=1):
    """Pontos = formula do T1, sem perfil e sem ruido. Os modelos TEM que aprender isso."""
    rng = np.random.default_rng(semente)
    df = pd.DataFrame({
        "acao": rng.choice(M.ACOES, n),
        "distancia": rng.integers(0, 3, n),
        "tremendo": rng.integers(0, 2, n),
        "idade": rng.choice(M.IDADES, n),          # irrelevantes de proposito
        "sozinho": rng.integers(0, 2, n),
        "horario": rng.choice(M.HORARIOS, n),
    })
    base = np.where(df["acao"] == "derrubar", 3, 2)
    pts = base // (1 + df["distancia"].to_numpy())
    pts = pts + ((df["tremendo"].to_numpy() == 1) & (pts > 0))
    return M.codificar_dataframe(df), np.minimum(pts, 4)


def teste_arvore_recupera_regra_conhecida():
    X, y = _dados_regra_conhecida()
    tab = M.validar_arvore(X, y, range(1, 9))
    assert tab["acc_val"].max() > 0.99, tab["acc_val"].max()


def teste_knn_recupera_regra_conhecida():
    X, y = _dados_regra_conhecida()
    tab = M.validar_knn(X, y, [1, 5])
    assert tab.loc[tab.k == 5, "acc_val"].iloc[0] > 0.99


# ------------------------------------------------------------------ validacao
def teste_particoes_estratificadas():
    X, y, _ = dados()
    folds = M.particoes(y)
    assert len(folds) == 10
    todos_valid = np.concatenate([va for _, va in folds])
    assert sorted(todos_valid) == list(range(len(y)))          # cada exemplo valida 1 vez
    for tr, va in folds:
        assert not set(tr) & set(va)                           # treino e validacao separados
        for c in np.unique(y):
            assert abs(np.mean(y[va] == c) - np.mean(y == c)) < 0.02, c   # proporcao mantida


def teste_validacao_arvore_comportamento():
    X, y, _ = dados()
    tab = M.validar_arvore(X, y)
    assert len(tab) == 15
    assert tab["acc_val"].iloc[0] < tab["acc_val"].max()                 # profundidade 1 = underfitting
    assert (np.diff(tab["acc_treino"]) > -0.002).all()                   # treino so sobe
    assert tab["acc_treino"].iloc[-1] >= tab["acc_val"].iloc[-1]         # treino >= validacao


def teste_knn_grupo_proximo_do_sklearn():
    """Com dados discretos ha muitos empates de distancia, entao nao sao identicos, mas devem ser proximos."""
    X, y, _ = dados()
    ks = [1, 3, 5, 9, 15, 21]
    g = M.validar_knn(X, y, ks, "grupo")["acc_val"].to_numpy()
    s = M.validar_knn(X, y, ks, "sklearn")["acc_val"].to_numpy()
    assert np.abs(g - s).max() < 0.03, np.abs(g - s).max()


# --------------------------------------------------------------- prever_susto
def _preparar_prever():
    M.definir_dados(caminho_dados())


def teste_prever_susto_formato():
    _preparar_prever()
    r = M.prever_susto(SITUACAO)
    assert isinstance(r, int) and 0 <= r <= 4
    assert M.prever_susto(dict(SITUACAO, tremendo=True, sozinho=False)) == \
           M.prever_susto(dict(SITUACAO, tremendo=1, sozinho=0))
    assert M.prever_susto(SITUACAO) == r                                 # deterministico


def teste_prever_susto_fora_do_alcance_e_zero():
    _preparar_prever()
    assert M.prever_susto(dict(SITUACAO, distancia=3)) == 0
    assert M.prever_susto(dict(SITUACAO, distancia=7)) == 0


def teste_prever_susto_rejeita_entrada_invalida():
    _preparar_prever()
    try:
        M.prever_susto(dict(SITUACAO, acao="gritar"))
    except ValueError:
        return
    raise AssertionError("deveria levantar ValueError")


def teste_prever_susto_sensato():
    """Em media, quanto mais perto, maior o susto previsto; derrubar de perto > barulho de longe."""
    _preparar_prever()
    media = {}
    for d in (0, 1, 2):
        previsoes = [M.prever_susto({"acao": a, "distancia": d, "tremendo": t, "idade": i,
                                     "sozinho": s, "horario": h})
                     for a in M.ACOES for t in (0, 1) for i in M.IDADES
                     for s in (0, 1) for h in M.HORARIOS]
        media[d] = np.mean(previsoes)
    assert media[0] > media[1] >= media[2], media
    perto = M.prever_susto(dict(SITUACAO, distancia=0, tremendo=1, idade="adulto"))
    longe = M.prever_susto(dict(SITUACAO, acao="barulho", distancia=2, tremendo=0, idade="adulto"))
    assert perto > longe


def teste_prever_susto_rapido():
    _preparar_prever()
    M.prever_susto(SITUACAO)                    # a primeira chamada treina o modelo
    inicio = time.time()
    for _ in range(10000):
        M.prever_susto(SITUACAO)
    assert time.time() - inicio < 2.0


if __name__ == "__main__":
    print("Dados usados:", caminho_dados() or "dados.csv real", "\n")
    testes = [(nome, f) for nome, f in list(globals().items())
              if nome.startswith("teste_") and callable(f)]
    falhas = 0
    for nome, f in testes:
        try:
            f()
            print(f"ok     {nome}")
        except Exception as erro:               # AssertionError ou erro de execucao
            falhas += 1
            print(f"FALHOU {nome}: {type(erro).__name__}: {erro}")
    print(f"\n{len(testes) - falhas}/{len(testes)} testes passaram")