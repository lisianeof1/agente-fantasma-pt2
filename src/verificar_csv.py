"""
verificar_csv.py - confere se o dados.csv segue o contrato do grupo.

Uso (a partir da raiz do repositorio):
    python src/verificar_csv.py                  # procura o dados.csv sozinho
    python src/verificar_csv.py caminho/do.csv   # confere um arquivo especifico
"""
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
COLUNAS = ["acao", "distancia", "tremendo", "idade", "sozinho", "horario", "pontos"]
VALORES_OK = {
    "acao": {"barulho", "derrubar"},
    "distancia": {0, 1, 2},
    "tremendo": {0, 1},
    "idade": {"crianca", "adulto", "idoso"},
    "sozinho": {0, 1},
    "horario": {"noite", "madrugada"},
    "pontos": {0, 1, 2, 3, 4},
}


def achar_csv():
    """Procura o dados.csv nos lugares onde ele costuma ficar."""
    candidatos = [RAIZ / "dados.csv", RAIZ / "src" / "dados.csv", RAIZ / "dados" / "dados.csv"]
    for c in candidatos:
        if c.exists():
            return c
    print("[ERRO] nao achei o dados.csv em nenhum destes lugares:")
    for c in candidatos:
        print("  ", c)
    sys.exit(1)


def main():
    caminho = Path(sys.argv[1]) if len(sys.argv) > 1 else achar_csv()
    df = pd.read_csv(caminho)
    erros = 0

    print(f"Arquivo: {caminho}")
    print(f"Linhas: {len(df)}")

    if list(df.columns) != COLUNAS:
        print(f"[ERRO] colunas esperadas {COLUNAS}, encontradas {list(df.columns)}")
        erros += 1
    else:
        print("[OK] colunas corretas, na ordem certa")

    if "perfil" in df.columns:
        print("[ERRO] a coluna 'perfil' nao pode estar no CSV!")
        erros += 1

    if df.isnull().any().any():
        print("[ERRO] existem valores vazios")
        erros += 1
    else:
        print("[OK] sem valores vazios")

    for col, validos in VALORES_OK.items():
        if col in df.columns:
            achados = set(v.item() if hasattr(v, "item") else v for v in df[col].unique())
            fora = achados - validos
            if fora:
                print(f"[ERRO] coluna '{col}' tem valores inesperados: {fora}")
                erros += 1
            else:
                print(f"[OK] '{col}' so tem valores validos: {sorted(achados, key=str)}")

    if "pontos" in df.columns:
        print("\nExemplos por classe (pontos):")
        cont = df["pontos"].value_counts().sort_index()
        for classe, n in cont.items():
            print(f"  classe {classe}: {n:5d}  ({100 * n / len(df):4.1f}%)")
        if cont.min() < 10:
            print("[AVISO] alguma classe tem menos de 10 exemplos: "
                  "a validacao cruzada de 10 partes vai reclamar")

    print("\nRESULTADO:", "tudo certo" if erros == 0 else f"{erros} problema(s)")
    sys.exit(1 if erros else 0)


if __name__ == "__main__":
    main()