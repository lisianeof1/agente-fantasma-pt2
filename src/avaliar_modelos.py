"""
avaliar_modelos.py - roda TODA a avaliacao dos modelos e salva graficos e tabelas.

Uso (a partir da raiz do repositorio):
    python src/avaliar_modelos.py                                  # dados.csv real -> resultados/
    python src/avaliar_modelos.py src/dados_falso.csv resultados/falso   # CSV falso -> resultados/falso/

Saidas na pasta de resultados:
    arvore_profundidade.csv / .png    profundidade 1 a 15 (treino x validacao)
    knn_k.csv / .png                  k de 1 a 25 (grupo x scikit-learn)
    comparacao_modelos.csv            tabela da secao 8.4 do relatorio
    matrizes_confusao.png / .csv      matriz de confusao dos dois melhores modelos
    regras_arvore.txt                 regras da melhor arvore (export_text)
    regras_arvore_prof3.txt / .png    arvore pequena e legivel, para comentar no relatorio
    modelo_escolhido.json             modelo que o prever_susto usa (so para o dados.csv real)
    resumo.md                         todos os numeros importantes juntos
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # salva em arquivo, nao abre janela
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

import modelos as M


def formula_ingenua(df):
    """Previsao do fantasma ingenuo: formula do T1, como se todos fossem normais."""
    base = np.where(df["acao"] == "derrubar", 3, 2)
    pontos = base // (1 + df["distancia"].to_numpy())
    pontos = pontos + ((df["tremendo"].to_numpy() == 1) & (pontos > 0))
    return np.minimum(pontos, 4)


def pct(x):
    return f"{100 * x:.2f}"


def grafico_arvore(tab, melhor, saida):
    plt.figure(figsize=(9, 5))
    x = tab["profundidade"]
    plt.errorbar(x, 100 * tab["acc_treino"], yerr=100 * tab["desvio_treino"], marker="o",
                 capsize=3, label="Treino")
    plt.errorbar(x, 100 * tab["acc_val"], yerr=100 * tab["desvio_val"], marker="s",
                 capsize=3, label="Validação (10 partições)")
    plt.axvline(melhor, color="gray", linestyle="--", label=f"Melhor profundidade = {melhor}")
    plt.xlabel("Profundidade máxima da árvore")
    plt.ylabel("Acurácia (%)")
    plt.title("Árvore de decisão: treino × validação por profundidade")
    plt.xticks(x)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(saida, dpi=150)
    plt.close()


def grafico_knn(tab_grupo, tab_sk, melhor, saida):
    plt.figure(figsize=(9, 5))
    plt.errorbar(tab_grupo["k"], 100 * tab_grupo["acc_val"], yerr=100 * tab_grupo["desvio_val"],
                 marker="o", capsize=3, label="k-NN do grupo")
    plt.plot(tab_sk["k"], 100 * tab_sk["acc_val"], marker="x", linestyle="--",
             label="k-NN do scikit-learn (conferência)")
    plt.axvline(melhor, color="gray", linestyle="--", label=f"Melhor k = {melhor}")
    plt.xlabel("k (número de vizinhos)")
    plt.ylabel("Acurácia de validação (%)")
    plt.title("k-NN: acurácia de validação por k")
    plt.xticks(range(1, 26, 2))
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(saida, dpi=150)
    plt.close()


def grafico_confusao(matrizes, titulos, saida):
    fig, eixos = plt.subplots(1, len(matrizes), figsize=(6 * len(matrizes), 5))
    rotulos = ["0", "1", "2", "3", "4+"]
    for eixo, mat, titulo in zip(np.atleast_1d(eixos), matrizes, titulos):
        eixo.imshow(mat, cmap="Blues")
        eixo.set_xticks(range(5), rotulos)
        eixo.set_yticks(range(5), rotulos)
        eixo.set_xlabel("Classe prevista")
        eixo.set_ylabel("Classe real")
        eixo.set_title(titulo)
        for i in range(5):
            for j in range(5):
                cor = "white" if mat[i, j] > mat.max() / 2 else "black"
                eixo.text(j, i, mat[i, j], ha="center", va="center", color=cor)
    plt.tight_layout()
    plt.savefig(saida, dpi=150)
    plt.close()


def confusoes_mais_comuns(mat, n=3):
    """Pares (real -> previsto) errados mais frequentes."""
    erros = [(mat[i, j], i, j) for i in range(5) for j in range(5) if i != j]
    erros.sort(reverse=True)
    return [(i, j, int(q)) for q, i, j in erros[:n]]


def main():
    caminho = sys.argv[1] if len(sys.argv) > 1 else None
    saida = Path(sys.argv[2]) if len(sys.argv) > 2 else M.PASTA_RESULTADOS
    saida.mkdir(parents=True, exist_ok=True)
    inicio = time.time()

    X, y, df = M.carregar_dados(caminho)
    n = len(y)
    print(f"Dados: {n} exemplos, {X.shape[1]} atributos numericos")
    cont = pd.Series(y).value_counts().sort_index()
    print("Exemplos por classe:", {int(c): int(q) for c, q in cont.items()})

    # ---- referencias (nao precisam de treino) ----
    acc_maioria = cont.max() / n
    acc_formula = float(np.mean(formula_ingenua(df) == y))
    print(f"\nReferencia 1 - sempre prever a classe mais comum: {pct(acc_maioria)}%")
    print(f"Referencia 2 - formula do T1 (fantasma ingenuo):  {pct(acc_formula)}%")

    # ---- arvore ----
    print("\n[1/4] Arvore de decisao, profundidade 1 a 15 ...")
    arv = M.validar_arvore(X, y)
    p_arv = M.melhor_parametro(arv, "profundidade")
    arv.to_csv(saida / "arvore_profundidade.csv", index=False)
    grafico_arvore(arv, p_arv, saida / "arvore_profundidade.png")
    print((arv.assign(acc_treino=100 * arv.acc_treino, desvio_treino=100 * arv.desvio_treino,
                      acc_val=100 * arv.acc_val, desvio_val=100 * arv.desvio_val)
           .to_string(index=False, float_format=lambda v: f"{v:.2f}")))
    print(f"Melhor profundidade: {p_arv}")

    # ---- k-NN ----
    print("\n[2/4] k-NN do grupo e do scikit-learn, k de 1 a 25 ...")
    knn = M.validar_knn(X, y, implementacao="grupo")
    knn_sk = M.validar_knn(X, y, implementacao="sklearn")
    p_knn = M.melhor_parametro(knn, "k")
    p_sk = M.melhor_parametro(knn_sk, "k")
    comp = knn.merge(knn_sk, on="k", suffixes=("_grupo", "_sklearn"))
    comp["diferenca_pp"] = 100 * (comp["acc_val_grupo"] - comp["acc_val_sklearn"])
    comp.to_csv(saida / "knn_k.csv", index=False)
    grafico_knn(knn, knn_sk, p_knn, saida / "knn_k.png")
    print((comp.assign(acc_val_grupo=100 * comp.acc_val_grupo, desvio_val_grupo=100 * comp.desvio_val_grupo,
                       acc_val_sklearn=100 * comp.acc_val_sklearn, desvio_val_sklearn=100 * comp.desvio_val_sklearn)
           .to_string(index=False, float_format=lambda v: f"{v:.2f}")))
    dif_max = float(comp["diferenca_pp"].abs().max())
    print(f"Melhor k (grupo): {p_knn} | melhor k (sklearn): {p_sk} | maior diferenca entre os dois: {dif_max:.2f} p.p.")

    # ---- comparacao e matrizes de confusao ----
    print("\n[3/4] Comparacao e matrizes de confusao ...")
    lin_arv = arv[arv.profundidade == p_arv].iloc[0]
    lin_knn = knn[knn.k == p_knn].iloc[0]
    lin_sk = knn_sk[knn_sk.k == p_sk].iloc[0]
    tabela = pd.DataFrame([
        {"modelo": "Arvore de decisao", "parametro": f"profundidade = {p_arv}",
         "acuracia_media": 100 * lin_arv.acc_val, "desvio_padrao": 100 * lin_arv.desvio_val},
        {"modelo": "k-NN (grupo)", "parametro": f"k = {p_knn}",
         "acuracia_media": 100 * lin_knn.acc_val, "desvio_padrao": 100 * lin_knn.desvio_val},
        {"modelo": "k-NN (scikit-learn)", "parametro": f"k = {p_sk}",
         "acuracia_media": 100 * lin_sk.acc_val, "desvio_padrao": 100 * lin_sk.desvio_val},
    ])
    tabela.to_csv(saida / "comparacao_modelos.csv", index=False)
    print(tabela.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    pred_arv = M.previsoes_cv(X, y, "arvore", p_arv)
    pred_knn = M.previsoes_cv(X, y, "knn_grupo", p_knn)
    mat_arv = confusion_matrix(y, pred_arv, labels=M.CLASSES)
    mat_knn = confusion_matrix(y, pred_knn, labels=M.CLASSES)
    grafico_confusao([mat_arv, mat_knn],
                     [f"Árvore (prof. {p_arv})", f"k-NN do grupo (k = {p_knn})"],
                     saida / "matrizes_confusao.png")
    pd.DataFrame(mat_arv, index=[f"real_{c}" for c in M.CLASSES],
                 columns=[f"prev_{c}" for c in M.CLASSES]).to_csv(saida / "matriz_confusao_arvore.csv")
    pd.DataFrame(mat_knn, index=[f"real_{c}" for c in M.CLASSES],
                 columns=[f"prev_{c}" for c in M.CLASSES]).to_csv(saida / "matriz_confusao_knn.csv")
    print("\nMatriz de confusao da arvore (linhas = real, colunas = previsto):")
    print(mat_arv)
    conf_arv = confusoes_mais_comuns(mat_arv)
    conf_knn = confusoes_mais_comuns(mat_knn)
    print("Confusoes mais comuns da arvore (real -> previsto, quantidade):", conf_arv)

    # ---- regras ----
    print("\n[4/4] Regras da arvore ...")
    arvore_final = DecisionTreeClassifier(max_depth=p_arv, random_state=M.SEMENTE).fit(X, y)
    (saida / "regras_arvore.txt").write_text(
        export_text(arvore_final, feature_names=M.NOMES_ATRIBUTOS), encoding="utf-8")
    arvore3 = DecisionTreeClassifier(max_depth=3, random_state=M.SEMENTE).fit(X, y)
    texto3 = export_text(arvore3, feature_names=M.NOMES_ATRIBUTOS)
    (saida / "regras_arvore_prof3.txt").write_text(texto3, encoding="utf-8")
    plt.figure(figsize=(18, 8))
    plot_tree(arvore3, feature_names=M.NOMES_ATRIBUTOS, class_names=["0", "1", "2", "3", "4+"],
              filled=True, rounded=True, fontsize=8)
    plt.tight_layout()
    plt.savefig(saida / "regras_arvore_prof3.png", dpi=150)
    plt.close()
    print("Arvore de profundidade 3 (para comentar no relatorio):")
    print(texto3)
    imp = sorted(zip(M.NOMES_ATRIBUTOS, arvore_final.feature_importances_), key=lambda t: -t[1])
    print("Importancia dos atributos na melhor arvore:")
    for nome, v in imp:
        print(f"  {nome:20s} {100 * v:5.1f}%")

    # ---- modelo que o agente vai usar ----
    if caminho is None:                    # so grava se for o dados.csv real
        vencedor = ({"tipo": "knn", "parametro": p_knn, "acc_val": float(lin_knn.acc_val)}
                    if lin_knn.acc_val > lin_arv.acc_val
                    else {"tipo": "arvore", "parametro": p_arv, "acc_val": float(lin_arv.acc_val)})
        M.salvar_modelo_escolhido(vencedor)
        print(f"\nModelo escolhido para o agente: {vencedor}")
    else:
        vencedor = None

    # ---- resumo ----
    gap15 = arv[arv.profundidade == 15].iloc[0]
    resumo = [
        "# Resumo dos resultados dos modelos",
        "",
        f"- Exemplos: {n} | atributos numericos: {X.shape[1]} | particoes: {M.PARTICOES} | semente: {M.SEMENTE}",
        f"- Exemplos por classe: {{{', '.join(f'{int(c)}: {int(q)} ({100 * q / n:.1f}%)' for c, q in cont.items())}}}",
        f"- Referencia (classe mais comum): {pct(acc_maioria)}%",
        f"- Referencia (formula do T1, fantasma ingenuo): {pct(acc_formula)}%",
        "",
        "## Arvore de decisao",
        f"- Melhor profundidade: {p_arv} | acuracia de validacao {pct(lin_arv.acc_val)}% (desvio {pct(lin_arv.desvio_val)})",
        f"- Acuracia de treino na melhor profundidade: {pct(lin_arv.acc_treino)}%",
        f"- Profundidade 1: treino {pct(arv.iloc[0].acc_treino)}% | validacao {pct(arv.iloc[0].acc_val)}%",
        f"- Profundidade 15: treino {pct(gap15.acc_treino)}% | validacao {pct(gap15.acc_val)}%",
        "",
        "## k-NN",
        f"- Melhor k do grupo: {p_knn} | acuracia {pct(lin_knn.acc_val)}% (desvio {pct(lin_knn.desvio_val)})",
        f"- Melhor k do scikit-learn: {p_sk} | acuracia {pct(lin_sk.acc_val)}% (desvio {pct(lin_sk.desvio_val)})",
        f"- k = 1: {pct(knn.iloc[0].acc_val)}% | k = 25: {pct(knn.iloc[-1].acc_val)}%",
        f"- Maior diferenca grupo x scikit-learn em um mesmo k: {dif_max:.2f} p.p.",
        "",
        "## Confusoes mais comuns (real -> previsto, quantidade)",
        f"- Arvore: {conf_arv}",
        f"- k-NN do grupo: {conf_knn}",
        "",
        "## Atributos mais importantes na melhor arvore",
        *[f"- {nome}: {100 * v:.1f}%" for nome, v in imp],
        "",
        f"## Modelo escolhido para o agente: {vencedor if vencedor else '(CSV de teste: nao gravado)'}",
        "",
        "## Arvore de profundidade 3",
        "```",
        texto3.rstrip(),
        "```",
    ]
    (saida / "resumo.md").write_text("\n".join(resumo), encoding="utf-8")
    print(f"\nTudo salvo em {saida}  (resumo.md tem os numeros para o relatorio)")
    print(f"Tempo total: {time.time() - inicio:.0f} s")


if __name__ == "__main__":
    main()