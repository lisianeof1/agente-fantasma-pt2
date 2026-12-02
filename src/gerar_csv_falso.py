"""
gerar_csv_falso.py - gera dados SINTETICOS para desenvolver e testar os modelos.

NAO e o simulador oficial (esse e o ambiente.py / gerar_dados.py da Juliana).
Aqui o processo e simplificado: sorteia um perfil escondido, calcula os pontos
de susto com a formula do T1 + efeito do perfil + ruido, e descarta o perfil.
Serve para: (1) rodar o pipeline de ponta a ponta, (2) conferir que o codigo
funciona em qualquer CSV que siga o contrato do grupo.

Uso (a partir da raiz do repositorio):
    python src/gerar_csv_falso.py              # 5000 exemplos, semente 123
    python src/gerar_csv_falso.py 3000 7       # 3000 exemplos, semente 7
Saida: src/dados_falso.csv
"""
import csv
import random
import sys
from pathlib import Path

PASTA = Path(__file__).resolve().parent
SAIDA = PASTA / "dados_falso.csv"
COLUNAS = ["acao", "distancia", "tremendo", "idade", "sozinho", "horario", "pontos"]
BASE = {"barulho": 2, "derrubar": 3}


def sortear_perfil(rng, idade, horario):
    pesos = {
        "crianca": {"normal": 0.40, "medroso": 0.50, "cetico": 0.05, "dorminhoco": 0.05},
        "adulto":  {"normal": 0.70, "medroso": 0.10, "cetico": 0.10, "dorminhoco": 0.10},
        "idoso":   {"normal": 0.30, "medroso": 0.05, "cetico": 0.50, "dorminhoco": 0.15},
    }[idade].copy()
    if horario == "madrugada":
        pesos["dorminhoco"] += 0.25
    perfis = list(pesos)
    return rng.choices(perfis, weights=[pesos[p] for p in perfis])[0]


def pontos(rng, acao, distancia, tremendo, perfil):
    p = BASE[acao] // (1 + distancia)
    if perfil == "medroso":
        p = int(p * 1.5)
    elif perfil == "cetico" and acao == "barulho":
        p = min(p, 1)
    elif perfil == "dorminhoco" and distancia > 0:
        p = 0
    if p > 0 and tremendo:
        p += 1
    if rng.random() < 0.20:
        p += rng.choice([-1, 1])
    return max(0, min(p, 4))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    semente = int(sys.argv[2]) if len(sys.argv) > 2 else 123
    rng = random.Random(semente)
    with open(SAIDA, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUNAS)
        for _ in range(n):
            acao = rng.choice(["barulho", "derrubar"])
            distancia = rng.randint(0, 2)
            tremendo = int(rng.random() < 0.5)
            idade = rng.choices(["crianca", "adulto", "idoso"], weights=[0.25, 0.5, 0.25])[0]
            sozinho = int(rng.random() < 0.5)
            horario = rng.choice(["noite", "madrugada"])
            perfil = sortear_perfil(rng, idade, horario)          # escondido
            w.writerow([acao, distancia, tremendo, idade, sozinho, horario,
                        pontos(rng, acao, distancia, tremendo, perfil)])
    print(f"{n} exemplos sinteticos salvos em {SAIDA} (semente {semente})")


if __name__ == "__main__":
    main()