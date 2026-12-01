"""
testes_ambiente.py - Testes das regras do ambiente.

Uso:
    python testes_ambiente.py
"""

import random

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))

from ambiente import (PROB_RUIDO, acoes_possiveis, aplicar,
                      criar_cenario, estado_inicial, objetivo, pontos_susto,
                      sortear_perfil)


def casa_t1():
    """Cenario desafiador com todos normais: deve se comportar como no T1."""
    return criar_cenario("desafiador",
                         idades={"ana": "adulto", "bruno": "adulto"},
                         perfis={"ana": "normal", "bruno": "normal"},
                         horario="noite")


def teste_plano_t1_custo_14():
    """Reaplica o plano de custo 14 do T1 e confere energia e sustos."""
    casa = casa_t1()
    e = estado_inicial(casa)
    plano = [
        (("derrubar", "quadro_chave"), 8, 0),
        (("mover", "sala", "corredor"), 7, 0),
        (("remover", "armario"), 5, 0),
        (("mover", "corredor", "cozinha"), 4, 0),
        (("mover", "cozinha", "biblioteca"), 3, 0),
        (("usar", "espelho_biblioteca"), 8, 0),
        (("mover", "biblioteca", "quarto"), 7, 0),
        (("barulho", "quarto"), 5, 2),
        (("derrubar", "vaso_quarto"), 3, 5),
        (("derrubar", "livro_quarto"), 1, 8),
    ]
    total = 0
    for acao, energia_esperada, susto_esperado in plano:
        e, custo, _ = aplicar(casa, e, acao, ruido=False)
        total += custo
        assert e.energia == energia_esperada, (acao, e.energia)
        assert e.susto("ana") == susto_esperado, (acao, e.susto("ana"))
        assert e.susto("bruno") == susto_esperado, (acao, e.susto("bruno"))
    assert total == 14
    assert objetivo(e)


def teste_porta_trancada_ate_derrubar_quadro():
    casa = casa_t1()
    e = estado_inicial(casa)
    for acao in [("mover", "sala", "corredor"), ("remover", "armario"),
                 ("mover", "corredor", "cozinha"), ("mover", "cozinha", "biblioteca")]:
        e, _, _ = aplicar(casa, e, acao, ruido=False)
    assert ("mover", "biblioteca", "quarto") not in acoes_possiveis(casa, e)
    # com 5 de energia nao da para arrombar (custa 6); com 6 da
    assert e.energia == 5
    assert ("arrombar", "porta_quarto") not in acoes_possiveis(casa, e)
    e6 = e.__class__(e.comodo, 6, e.sustos, e.feitos)
    assert ("arrombar", "porta_quarto") in acoes_possiveis(casa, e6)
    # derrubar o quadro_chave (na sala) abre a porta
    aberta = e.__class__(e.comodo, e.energia, e.sustos,
                         e.feitos | {("derrubado", "quadro_chave")})
    assert ("mover", "biblioteca", "quarto") in acoes_possiveis(casa, aberta)


def teste_movel_bloqueia():
    casa = casa_t1()
    e, _, _ = aplicar(casa, estado_inicial(casa), ("mover", "sala", "corredor"), ruido=False)
    assert ("mover", "corredor", "cozinha") not in acoes_possiveis(casa, e)


def teste_espelho_nao_passa_do_maximo():
    casa = casa_t1()
    e = estado_inicial(casa)
    # com energia cheia, o espelho nao aparece como acao
    e = e.__class__("biblioteca", 10, e.sustos, e.feitos)
    assert ("usar", "espelho_biblioteca") not in acoes_possiveis(casa, e)
    e = e.__class__("biblioteca", 7, e.sustos, e.feitos)
    e, _, _ = aplicar(casa, e, ("usar", "espelho_biblioteca"), ruido=False)
    assert e.energia == 10


def teste_perfis():
    # normal: igual ao T1
    assert pontos_susto("barulho", 0, False, "normal", ruido=False) == 2
    assert pontos_susto("derrubar", 1, False, "normal", ruido=False) == 1
    assert pontos_susto("derrubar", 2, False, "normal", ruido=False) == 1
    assert pontos_susto("barulho", 2, False, "normal", ruido=False) == 0
    assert pontos_susto("derrubar", 3, False, "normal", ruido=False) == 0
    # medroso: x1,5
    assert pontos_susto("derrubar", 0, False, "medroso", ruido=False) == 4
    assert pontos_susto("barulho", 0, False, "medroso", ruido=False) == 3
    # cetico: barulho rende no maximo 1, derrubar normal
    assert pontos_susto("barulho", 0, False, "cetico", ruido=False) == 1
    assert pontos_susto("derrubar", 0, False, "cetico", ruido=False) == 3
    # dorminhoco: so no mesmo comodo
    assert pontos_susto("derrubar", 1, False, "dorminhoco", ruido=False) == 0
    assert pontos_susto("derrubar", 0, False, "dorminhoco", ruido=False) == 3
    # bonus de quem ja treme, so se recebeu pontos
    assert pontos_susto("derrubar", 0, True, "normal", ruido=False) == 4
    assert pontos_susto("barulho", 2, True, "normal", ruido=False) == 0


def teste_ruido_perto_de_20_por_cento():
    rng = random.Random(0)
    n = 20000
    variou = sum(pontos_susto("derrubar", 0, False, "normal", rng) != 3 for _ in range(n))
    taxa = variou / n
    assert abs(taxa - PROB_RUIDO) < 0.015, taxa


def teste_ruido_nao_acorda_dorminhoco():
    rng = random.Random(0)
    assert all(pontos_susto("derrubar", 1, False, "dorminhoco", rng) == 0
               for _ in range(2000))


def teste_perfis_seguem_os_atributos():
    """Criancas devem ser mais medrosas e idosos mais ceticos."""
    rng = random.Random(1)
    def taxa(idade, perfil):
        n = 5000
        return sum(sortear_perfil(idade, "noite", False, rng) == perfil
                   for _ in range(n)) / n
    assert taxa("crianca", "medroso") > taxa("idoso", "medroso")
    assert taxa("idoso", "cetico") > taxa("crianca", "cetico")


def teste_cenario_impossivel_sem_saida():
    casa = criar_cenario("impossivel", random.Random(0))
    e, _, _ = aplicar(casa, estado_inicial(casa), ("mover", "sala", "corredor"), random.Random(0))
    # no corredor, so resta fazer barulho, e ninguem esta ao alcance
    e2, _, ganhos = aplicar(casa, e, ("barulho", "corredor"), random.Random(0))
    assert ganhos == {}
    assert not objetivo(e2)


def teste_sozinho():
    casa = criar_cenario("desafiador", random.Random(3))
    assert all(not m.sozinho for m in casa.moradores)       # ana e bruno juntos
    casa = criar_cenario("simples", random.Random(3))
    assert casa.moradores[0].sozinho                          # maria sozinha


if __name__ == "__main__":
    testes = [(nome, f) for nome, f in list(globals().items())
              if nome.startswith("teste_") and callable(f)]
    falhas = 0
    for nome, f in testes:
        try:
            f()
            print(f"ok     {nome}")
        except AssertionError as erro:
            falhas += 1
            print(f"FALHOU {nome}: {erro}")
    print(f"\n{len(testes) - falhas}/{len(testes)} testes passaram")