"""
O que e fixo e conhecido pelo fantasma:
    planta da casa (comodos, conexoes, portas, moveis, objetos, espelhos),
    posicao dos moradores, regras e custos, e os atributos visiveis de cada
    morador (idade, se esta sozinho no comodo, horario).
O que e escondido
    o perfil de cada morador (normal, medroso, cetico, dorminhoco),
    sorteado quando a casa e criada e constante depois disso.
O que e aleatorio
    o sorteio do perfil (uma vez, no inicio) e o ruido de +-1 ponto
    em cada acao de susto.

Uso basico
    import random
    from ambiente import criar_cenario, estado_inicial, acoes_possiveis, aplicar

    rng = random.Random(42)
    casa = criar_cenario("desafiador", rng)
    estado = estado_inicial(casa)
    for acao in acoes_possiveis(casa, estado):
        print(acao)
    estado, custo, ganhos = aplicar(casa, estado, ("derrubar", "quadro_chave"), rng)
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Parametros (os mesmos do T1, mais os do T2)
# ---------------------------------------------------------------------------

ENERGIA_INICIAL = 10
ENERGIA_MAX = 10
RECARGA = 5            # energia devolvida por um espelho
SUSTO_TREMOR = 4       # a partir daqui o morador treme
SUSTO_MAX = 8          # a partir daqui o morador foge
BONUS_TREMOR = 1       # bonus para quem ja tremia e recebeu pontos
ALCANCE = 2            # alcance maximo do susto, em passagens

CUSTO = {
    "mover": 1,
    "barulho": 2,
    "derrubar": 2,
    "remover": 2,
    "arrombar": 6,
    "usar": 0,
}

BASE_SUSTO = {"barulho": 2, "derrubar": 3}

PROB_RUIDO = 0.2       # chance de o resultado variar +-1 ponto

PERFIS = ("normal", "medroso", "cetico", "dorminhoco")
IDADES = ("crianca", "adulto", "idoso")
HORARIOS = ("noite", "madrugada")

# Pesos de cada perfil por faixa de idade (normalizados no sorteio).
# A ligacao e forte de proposito: se for fraca, os atributos visiveis
# nao dizem nada sobre o perfil e o modelo nao tem o que aprende
PESOS_PERFIL = {
    "crianca": {"normal": 0.5, "medroso": 9.0, "cetico": 0.1, "dorminhoco": 0.4},
    "adulto":  {"normal": 7.0, "medroso": 0.5, "cetico": 1.5, "dorminhoco": 1.0},
    "idoso":   {"normal": 0.5, "medroso": 0.3, "cetico": 8.0, "dorminhoco": 1.2},
}
MULT_MADRUGADA_DORMINHOCO = 3.0   # de madrugada ha mais dorminhocos
MULT_SOZINHO_MEDROSO = 1.5        # quem esta sozinho tende a ser mais medroso


# ---------------------------------------------------------------------------
# Estruturas
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Morador:
    nome: str
    comodo: str
    idade: str          # visivel
    sozinho: bool       # visivel
    perfil: str         # ESCONDIDO: o agente nao deve ler este campo


@dataclass(frozen=True)
class Objeto:
    nome: str
    comodo: str
    abre: str | None = None     # id da porta que o objeto abre ao cair


@dataclass(frozen=True)
class Passagem:
    """Porta trancada ou movel que bloqueia a passagem de -> para."""
    id: str
    de: str
    para: str


@dataclass
class Casa:
    nome: str
    inicio: str
    conexoes: dict[str, list[str]]
    moradores: list[Morador]
    objetos: list[Objeto]
    portas: list[Passagem] = field(default_factory=list)
    moveis: list[Passagem] = field(default_factory=list)
    espelhos: dict[str, str] = field(default_factory=dict)   # nome -> comodo
    horario: str = "noite"                                    # visivel
    dist: dict[str, dict[str, int]] = field(init=False)

    def __post_init__(self):
        self.dist = distancias(self.conexoes)

    def distancia(self, de: str, para: str) -> int | None:
        """Menor numero de passagens de -> para (None se inalcancavel).
        Segue as conexoes direcionadas e ignora portas e moveis,
        porque o susto atravessa obstaculos (regra do T1)."""
        return self.dist.get(de, {}).get(para)


@dataclass(frozen=True)
class Estado:
    comodo: str
    energia: int
    sustos: tuple[tuple[str, int], ...]   # (nome, pontos), em ordem alfabetica
    feitos: frozenset[tuple[str, str]]    # ex.: ("derrubado", "vaso")

    def susto(self, nome: str) -> int:
        return dict(self.sustos)[nome]


# ---------------------------------------------------------------------------
# Distancias (BFS direcionada)
# ---------------------------------------------------------------------------

def distancias(conexoes: dict[str, list[str]]) -> dict[str, dict[str, int]]:
    comodos = set(conexoes)
    for destinos in conexoes.values():
        comodos.update(destinos)
    resultado = {}
    for origem in comodos:
        d = {origem: 0}
        fila = deque([origem])
        while fila:
            atual = fila.popleft()
            for prox in conexoes.get(atual, []):
                if prox not in d:
                    d[prox] = d[atual] + 1
                    fila.append(prox)
        resultado[origem] = d
    return resultado


# ---------------------------------------------------------------------------
# Perfis e calculo do susto
# ---------------------------------------------------------------------------

def sortear_perfil(idade: str, horario: str, sozinho: bool, rng: random.Random) -> str:
    pesos = dict(PESOS_PERFIL[idade])
    if horario == "madrugada":
        pesos["dorminhoco"] *= MULT_MADRUGADA_DORMINHOCO
    if sozinho:
        pesos["medroso"] *= MULT_SOZINHO_MEDROSO
    return rng.choices(PERFIS, weights=[pesos[p] for p in PERFIS])[0]


def pontos_base(acao: str, distancia: int | None) -> int:
    """Formula do T1: base // (1 + distancia), ate o alcance maximo."""
    if distancia is None or distancia > ALCANCE:
        return 0
    return BASE_SUSTO[acao] // (1 + distancia)


def pontos_susto(acao: str, distancia: int | None, tremendo: bool, perfil: str,
                 rng: random.Random | None = None, ruido: bool = True) -> int:
    """Pontos que UM morador recebe de uma acao de susto.

    Ordem do calculo:
      1. pontos base (formula do T1);
      2. efeito do perfil;
      3. bonus de +1 se ja tremia e recebeu algum ponto;
      4. ruido de +-1 com chance PROB_RUIDO, so se recebeu algum ponto.
    O limite de 8 e aplicado depois, em aplicar().

    Com perfil="normal" e ruido=False, e exatamente a regra do T1
    (e o que o fantasma ingenuo usa como previsao).
    """
    pontos = pontos_base(acao, distancia)

    if perfil == "medroso":
        pontos = pontos * 3 // 2
    elif perfil == "cetico" and acao == "barulho":
        pontos = min(pontos, 1)
    elif perfil == "dorminhoco" and distancia != 0:
        pontos = 0

    if pontos > 0 and tremendo:
        pontos += BONUS_TREMOR

    if ruido and pontos > 0:
        if rng is None:
            raise ValueError("passe um rng para usar o ruido")
        if rng.random() < PROB_RUIDO:
            pontos += rng.choice((-1, 1))

    return max(pontos, 0)


# ---------------------------------------------------------------------------
# Estado, acoes e transicao
# ---------------------------------------------------------------------------

def estado_inicial(casa: Casa) -> Estado:
    sustos = tuple(sorted((m.nome, 0) for m in casa.moradores))
    return Estado(casa.inicio, ENERGIA_INICIAL, sustos, frozenset())


def objetivo(estado: Estado) -> bool:
    return all(p >= SUSTO_MAX for _, p in estado.sustos)


def porta_aberta(casa: Casa, estado: Estado, porta: Passagem) -> bool:
    if ("arrombada", porta.id) in estado.feitos:
        return True
    return any(o.abre == porta.id and ("derrubado", o.nome) in estado.feitos
               for o in casa.objetos)


def passagem_livre(casa: Casa, estado: Estado, de: str, para: str) -> bool:
    if para not in casa.conexoes.get(de, []):
        return False
    for porta in casa.portas:
        if (porta.de, porta.para) == (de, para) and not porta_aberta(casa, estado, porta):
            return False
    for movel in casa.moveis:
        if (movel.de, movel.para) == (de, para) and ("removido", movel.id) not in estado.feitos:
            return False
    return True


def acoes_possiveis(casa: Casa, estado: Estado) -> list[tuple[str, ...]]:
    """Acoes que podem ser executadas agora, com energia suficiente.

    Diferente do T1, barulho e derrubar NAO exigem assustar alguem:
    como o perfil e escondido, o agente nao sabe de antemao se vai
    assustar; quem decide se vale a pena e o agente.
    """
    aqui = estado.comodo
    acoes = []

    for destino in casa.conexoes.get(aqui, []):
        if passagem_livre(casa, estado, aqui, destino):
            acoes.append(("mover", aqui, destino))

    if ("barulho", aqui) not in estado.feitos:
        acoes.append(("barulho", aqui))

    for obj in casa.objetos:
        if obj.comodo == aqui and ("derrubado", obj.nome) not in estado.feitos:
            acoes.append(("derrubar", obj.nome))

    for movel in casa.moveis:
        if movel.de == aqui and ("removido", movel.id) not in estado.feitos:
            acoes.append(("remover", movel.id))

    for porta in casa.portas:
        if porta.de == aqui and not porta_aberta(casa, estado, porta):
            acoes.append(("arrombar", porta.id))

    for nome, comodo in casa.espelhos.items():
        if (comodo == aqui and ("usado", nome) not in estado.feitos
                and estado.energia < ENERGIA_MAX):
            acoes.append(("usar", nome))

    return [a for a in acoes if estado.energia >= CUSTO[a[0]]]


def aplicar(casa: Casa, estado: Estado, acao: tuple[str, ...],
            rng: random.Random | None = None, ruido: bool = True
            ) -> tuple[Estado, int, dict[str, int]]:
    """Executa a acao no ambiente REAL (com o perfil escondido).

    Devolve (novo_estado, custo_da_acao, pontos_ganhos_por_morador).
    Levanta ValueError se a acao nao for possivel no estado atual.
    """
    if acao not in acoes_possiveis(casa, estado):
        raise ValueError(f"acao invalida em {estado.comodo}: {acao}")

    tipo = acao[0]
    custo = CUSTO[tipo]
    comodo = estado.comodo
    energia = estado.energia - custo
    feitos = set(estado.feitos)
    sustos = dict(estado.sustos)
    ganhos: dict[str, int] = {}

    if tipo == "mover":
        comodo = acao[2]
    elif tipo in ("barulho", "derrubar"):
        if tipo == "barulho":
            feitos.add(("barulho", comodo))
        else:
            feitos.add(("derrubado", acao[1]))
        for m in casa.moradores:
            atual = sustos[m.nome]
            if atual >= SUSTO_MAX:          # ja fugiu
                continue
            d = casa.distancia(comodo, m.comodo)
            p = pontos_susto(tipo, d, atual >= SUSTO_TREMOR, m.perfil, rng, ruido)
            if p > 0:
                sustos[m.nome] = min(atual + p, SUSTO_MAX)
                ganhos[m.nome] = p
    elif tipo == "remover":
        feitos.add(("removido", acao[1]))
    elif tipo == "arrombar":
        feitos.add(("arrombada", acao[1]))
    elif tipo == "usar":
        feitos.add(("usado", acao[1]))
        energia = min(estado.energia + RECARGA, ENERGIA_MAX)

    novo = Estado(comodo, energia, tuple(sorted(sustos.items())), frozenset(feitos))
    return novo, custo, ganhos


# ---------------------------------------------------------------------------
# Cenarios (planta igual a do T1)
# ---------------------------------------------------------------------------

CENARIOS = {
    "simples": dict(
        inicio="sala",
        conexoes={"sala": ["corredor"], "corredor": ["cozinha"]},
        moradores=[("maria", "cozinha")],
        objetos=[Objeto("vaso", "cozinha"), Objeto("brinquedo", "cozinha")],
    ),
    "desafiador": dict(
        inicio="sala",
        conexoes={"sala": ["corredor"], "corredor": ["cozinha"],
                  "cozinha": ["biblioteca"], "biblioteca": ["quarto"]},
        moradores=[("ana", "quarto"), ("bruno", "quarto")],
        objetos=[Objeto("quadro_chave", "sala", abre="porta_quarto"),
                 Objeto("vaso_quarto", "quarto"),
                 Objeto("livro_quarto", "quarto")],
        portas=[Passagem("porta_quarto", "biblioteca", "quarto")],
        moveis=[Passagem("armario", "corredor", "cozinha")],
        espelhos={"espelho_biblioteca": "biblioteca"},
    ),
    "impossivel": dict(
        inicio="sala",
        conexoes={"sala": ["corredor"]},
        moradores=[("joao", "quarto_isolado")],
        objetos=[],
    ),
}


def criar_cenario(nome: str, rng: random.Random | None = None,
                  idades: dict[str, str] | None = None,
                  perfis: dict[str, str] | None = None,
                  horario: str | None = None) -> Casa:
    """Monta um cenario. O que nao for informado e sorteado com o rng.

    Exemplos:
        criar_cenario("desafiador", random.Random(1))       # tudo sorteado
        criar_cenario("desafiador", perfis={"ana": "normal", "bruno": "normal"},
                      idades={"ana": "adulto", "bruno": "adulto"},
                      horario="noite")                       # tudo fixo
    """
    base = CENARIOS[nome]
    rng = rng or random.Random()
    idades = idades or {}
    perfis = perfis or {}
    if horario is None:
        horario = rng.choice(HORARIOS)

    por_comodo: dict[str, int] = {}
    for _, comodo in base["moradores"]:
        por_comodo[comodo] = por_comodo.get(comodo, 0) + 1

    moradores = []
    for nome_m, comodo in base["moradores"]:
        idade = idades.get(nome_m) or rng.choice(IDADES)
        sozinho = por_comodo[comodo] == 1
        perfil = perfis.get(nome_m) or sortear_perfil(idade, horario, sozinho, rng)
        moradores.append(Morador(nome_m, comodo, idade, sozinho, perfil))

    return Casa(
        nome=nome,
        inicio=base["inicio"],
        conexoes={k: list(v) for k, v in base["conexoes"].items()},
        moradores=moradores,
        objetos=list(base["objetos"]),
        portas=list(base.get("portas", [])),
        moveis=list(base.get("moveis", [])),
        espelhos=dict(base.get("espelhos", {})),
        horario=horario,
    )