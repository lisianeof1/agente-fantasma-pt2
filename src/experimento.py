"""
experimento.py - Compara os tres fantasmas (Vitoria).

Roda o ingenuo, o aprendiz e o oraculo nas MESMAS casas sorteadas (cenarios
simples e desafiador do T1, com idade, horario e perfil sorteados pelo
ambiente da Juliana) e mede, para cada fantasma:
  - taxa de sucesso (% de casas em que todos fugiram)
  - energia media gasta nas casas em que deu certo
  - numero medio de acoes nas casas em que deu certo
Tambem confere que, no cenario impossivel, os tres falham.

Uso (a partir da raiz do repositorio, depois de rodar src/avaliar_modelos.py):
    python src/experimento.py            # 200 casas, semente 42
    python src/experimento.py 400 7      # 400 casas, semente 7

Saidas em resultados/experimento/:
    resultados_por_casa.csv   uma linha por casa e por fantasma
    tabela_fantasmas.csv      a tabela da secao 8.6 do relatorio
    grafico_fantasmas.png     grafico de barras
    exemplo_execucao.txt      ingenuo x aprendiz na mesma casa (secao 8.7)
    resumo.md                 os numeros principais juntos
"""

import csv
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from agente import NOMES, Agente
from ambiente import criar_cenario

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = RAIZ / "resultados" / "experimento"
FANTASMAS = ["ingenuo", "aprendiz", "oraculo"]


def sortear_casas(n, semente):
    """Metade simples, metade desafiador; cada casa com sua propria semente."""
    return [criar_cenario("simples" if i % 2 == 0 else "desafiador",
                          random.Random(semente * 100_000 + i))
            for i in range(n)]


def rodar(casa, fantasma, semente_ruido):
    """A mesma semente de ruido para os tres fantasmas na mesma casa:
    a sorte comeca igual e a comparacao e justa."""
    return Agente(casa, fantasma, random.Random(semente_ruido)).rodar()


def media(valores):
    return sum(valores) / len(valores) if valores else float("nan")


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    semente = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    SAIDA.mkdir(parents=True, exist_ok=True)

    casas = sortear_casas(n, semente)
    linhas = []
    previsoes = {f: [] for f in FANTASMAS}      # (previsto, real) de todos os sustos
    for i, casa in enumerate(casas):
        for f in FANTASMAS:
            r = rodar(casa, f, semente * 1_000 + i)
            previsoes[f].extend(r["previsoes"])
            linhas.append({
                "casa": i, "cenario": casa.nome, "horario": casa.horario,
                "moradores": "/".join(f"{m.idade}-{m.perfil}" for m in casa.moradores),
                "fantasma": f, "sucesso": int(r["sucesso"]),
                "energia_gasta": r["energia_gasta"], "acoes": r["acoes"],
            })

    with open(SAIDA / "resultados_por_casa.csv", "w", newline="", encoding="utf-8") as arq:
        w = csv.DictWriter(arq, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)

    # ---- tabela da secao 8.6
    tabela = []
    for f in FANTASMAS:
        dele = [l for l in linhas if l["fantasma"] == f]
        ok = [l for l in dele if l["sucesso"]]
        tabela.append({
            "fantasma": NOMES[f],
            "taxa_sucesso_pct": round(100 * len(ok) / len(dele), 1),
            "energia_media": round(media([l["energia_gasta"] for l in ok]), 2),
            "acoes_medias": round(media([l["acoes"] for l in ok]), 2),
            # quanto o previsor acertou o susto real durante a execucao
            "acerto_previsao_pct": round(100 * media([p == r for p, r in previsoes[f]]), 1),
            "erro_medio_pontos": round(media([abs(p - r) for p, r in previsoes[f]]), 2),
        })
    with open(SAIDA / "tabela_fantasmas.csv", "w", newline="", encoding="utf-8") as arq:
        w = csv.DictWriter(arq, fieldnames=list(tabela[0]))
        w.writeheader()
        w.writerows(tabela)

    # ---- por cenario (ajuda na discussao)
    por_cenario = []
    for cen in ("simples", "desafiador"):
        for f in FANTASMAS:
            dele = [l for l in linhas if l["fantasma"] == f and l["cenario"] == cen]
            ok = [l for l in dele if l["sucesso"]]
            por_cenario.append((cen, NOMES[f], 100 * len(ok) / len(dele),
                                media([l["energia_gasta"] for l in ok])))

    # ---- casas em que todos os tres gastaram o mesmo (comparacao pareada)
    por_casa = {}
    for l in linhas:
        por_casa.setdefault(l["casa"], {})[l["fantasma"]] = l
    ambos = [c for c in por_casa.values() if c["ingenuo"]["sucesso"] and c["aprendiz"]["sucesso"]]
    economia = media([c["ingenuo"]["energia_gasta"] - c["aprendiz"]["energia_gasta"] for c in ambos])
    aprendiz_melhor = sum(c["aprendiz"]["energia_gasta"] < c["ingenuo"]["energia_gasta"] for c in ambos)
    aprendiz_pior = sum(c["aprendiz"]["energia_gasta"] > c["ingenuo"]["energia_gasta"] for c in ambos)
    so_aprendiz = sum(1 for c in por_casa.values()
                      if c["aprendiz"]["sucesso"] and not c["ingenuo"]["sucesso"])
    so_ingenuo = sum(1 for c in por_casa.values()
                     if c["ingenuo"]["sucesso"] and not c["aprendiz"]["sucesso"])

    # ---- cenario impossivel
    impossivel = {}
    for f in FANTASMAS:
        casa = criar_cenario("impossivel", random.Random(semente))
        impossivel[NOMES[f]] = rodar(casa, f, semente)["sucesso"]

    # ---- impressao
    print(f"{n} casas sorteadas (semente {semente})\n")
    print(f"{'Fantasma':<10}{'Sucesso (%)':>13}{'Energia média':>16}{'Ações médias':>15}"
          f"{'Acerto previsão (%)':>22}{'Erro médio':>12}")
    for t in tabela:
        print(f"{t['fantasma']:<10}{t['taxa_sucesso_pct']:>13}{t['energia_media']:>16}{t['acoes_medias']:>15}"
              f"{t['acerto_previsao_pct']:>22}{t['erro_medio_pontos']:>12}")
    print("\nPor cenário (sucesso %, energia média):")
    for cen, f, s, e in por_cenario:
        print(f"  {cen:<11}{f:<10}{s:6.1f}%  {e:6.2f}")
    print(f"\nCasas em que ingênuo e aprendiz tiveram sucesso: {len(ambos)}")
    print(f"  economia média do aprendiz: {economia:.2f} de energia")
    print(f"  aprendiz gastou menos em {aprendiz_melhor}, mais em {aprendiz_pior}")
    print(f"Só o aprendiz teve sucesso: {so_aprendiz} casas | só o ingênuo: {so_ingenuo} casas")
    print("\nCenário impossível:", ", ".join(f"{k}: {'falhou' if not v else 'SUCESSO?!'}"
                                            for k, v in impossivel.items()))

    # ---- grafico
    nomes = [t["fantasma"] for t in tabela]
    cores = ["#9e9e9e", "#6a5ad8", "#2e9e6b"]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4.4))
    ax1.bar(nomes, [t["taxa_sucesso_pct"] for t in tabela], color=cores)
    ax1.set_title("Taxa de sucesso")
    ax1.set_ylabel("% de casas em que todos fugiram")
    ax1.set_ylim(0, 105)
    ax2.bar(nomes, [t["energia_media"] for t in tabela], color=cores)
    ax2.set_title("Energia média gasta (casas com sucesso)")
    ax2.set_ylabel("energia")
    ax3.bar(nomes, [t["acerto_previsao_pct"] for t in tabela], color=cores)
    ax3.set_title("Acerto da previsão do susto")
    ax3.set_ylabel("% de previsões iguais ao susto real")
    ax3.set_ylim(0, 105)
    for ax, fmt in ((ax1, "{:.1f}%"), (ax2, "{:.2f}"), (ax3, "{:.1f}%")):
        for barra in ax.patches:
            ax.annotate(fmt.format(barra.get_height()),
                        (barra.get_x() + barra.get_width() / 2, barra.get_height()),
                        ha="center", va="bottom")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Os três fantasmas nas mesmas {n} casas sorteadas")
    fig.tight_layout()
    fig.savefig(SAIDA / "grafico_fantasmas.png", dpi=150)
    plt.close(fig)

    # ---- exemplo de execucao (8.7): a casa em que o aprendiz mais economizou
    candidatas = [(c["ingenuo"]["energia_gasta"] - c["aprendiz"]["energia_gasta"]
                   if c["ingenuo"]["sucesso"] else 99, i)
                  for i, c in por_casa.items() if c["aprendiz"]["sucesso"]]
    _, escolhida = max(candidatas) if candidatas else (0, 0)
    casa = casas[escolhida]
    with open(SAIDA / "exemplo_execucao.txt", "w", encoding="utf-8") as arq:
        arq.write(f"Casa {escolhida} (cenário {casa.nome}, {casa.horario})\n")
        for m in casa.moradores:
            arq.write(f"  {m.nome}: {m.idade}, sozinho={m.sozinho}, "
                      f"perfil escondido={m.perfil}\n")
        for f in ("ingenuo", "aprendiz"):
            r = rodar(casa, f, semente * 1_000 + escolhida)
            arq.write(f"\n{NOMES[f]} (energia gasta: {r['energia_gasta']}, "
                      f"{'sucesso' if r['sucesso'] else 'fracasso'})\n")
            for k, linha in enumerate(r["log"], 1):
                arq.write(f"  {k:2}. {linha}\n")

    # ---- resumo
    resumo = [
        "# Resumo do experimento dos três fantasmas", "",
        f"- Casas: {n} (metade simples, metade desafiador) | semente: {semente}", "",
        "| Fantasma | Sucesso (%) | Energia média | Ações médias | Acerto da previsão (%) | Erro médio (pontos) |",
        "|---|---:|---:|---:|---:|---:|",
        *[f"| {t['fantasma']} | {t['taxa_sucesso_pct']} | {t['energia_media']} | {t['acoes_medias']} "
          f"| {t['acerto_previsao_pct']} | {t['erro_medio_pontos']} |" for t in tabela], "",
        "Acerto da previsão: em cada susto executado, para cada morador ao alcance, se o susto",
        "previsto foi igual ao real (classes 0 a 4, 4 = 4 ou mais).", "",
        "## Por cenário (sucesso %, energia média)",
        *[f"- {cen}, {f}: {s:.1f}%, {e:.2f}" for cen, f, s, e in por_cenario], "",
        "## Aprendiz × ingênuo, casa a casa",
        f"- Casas em que os dois tiveram sucesso: {len(ambos)}",
        f"- Economia média do aprendiz nessas casas: {economia:.2f} de energia",
        f"- Aprendiz gastou menos em {aprendiz_melhor} e mais em {aprendiz_pior}",
        f"- Só o aprendiz teve sucesso: {so_aprendiz} | só o ingênuo: {so_ingenuo}", "",
        "## Cenário impossível",
        *[f"- {k}: {'falhou' if not v else 'SUCESSO (conferir!)'}" for k, v in impossivel.items()], "",
        f"Exemplo de execução: casa {escolhida} (exemplo_execucao.txt)",
    ]
    (SAIDA / "resumo.md").write_text("\n".join(resumo), encoding="utf-8")
    print(f"\nTudo salvo em {SAIDA}")


if __name__ == "__main__":
    main()