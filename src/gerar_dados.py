"""

Gera o historico de assombracoes (dados.csv) para os modelos.

Cada linha e uma acao de susto aplicada a um morador sorteado.
O perfil NAO vai para o CSV: e justamente o que o agente nao conhece.

Uso:
    python gerar_dados.py                 # 5000 exemplos, semente 42
    python gerar_dados.py 8000 7 dados.csv
"""

import csv
import random
import sys
from collections import Counter

from ambiente import ALCANCE, HORARIOS, IDADES, pontos_susto, sortear_perfil

COLUNAS = ["acao", "distancia", "tremendo", "idade", "sozinho", "horario", "pontos"]


def gerar(n: int, semente: int) -> list[dict]:
    rng = random.Random(semente)
    linhas = []
    for _ in range(n):
        idade = rng.choice(IDADES)
        horario = rng.choice(HORARIOS)
        sozinho = rng.random() < 0.5
        perfil = sortear_perfil(idade, horario, sozinho, rng)

        acao = rng.choice(("barulho", "derrubar"))
        distancia = rng.randint(0, ALCANCE)
        tremendo = rng.random() < 0.5

        pontos = pontos_susto(acao, distancia, tremendo, perfil, rng, ruido=True)
        linhas.append({
            "acao": acao,
            "distancia": distancia,
            "tremendo": int(tremendo),
            "idade": idade,
            "sozinho": int(sozinho),
            "horario": horario,
            "pontos": min(pontos, 4),     # classes 0, 1, 2, 3 e 4 (= 4 ou mais)
        })
    return linhas


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    semente = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    saida = sys.argv[3] if len(sys.argv) > 3 else "dados.csv"

    linhas = gerar(n, semente)
    with open(saida, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=COLUNAS)
        escritor.writeheader()
        escritor.writerows(linhas)

    contagem = Counter(l["pontos"] for l in linhas)
    print(f"{n} exemplos salvos em {saida} (semente {semente})")
    print("Exemplos por classe de pontos:")
    for classe in sorted(contagem):
        rotulo = "4+" if classe == 4 else str(classe)
        print(f"  {rotulo}: {contagem[classe]} ({contagem[classe] / n:.1%})")


if __name__ == "__main__":
    main()