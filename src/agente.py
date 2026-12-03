"""
agente.py - Agente Fantasma com politica gulosa e previsor trocavel (Vitoria).

Ideia: a cada passo, o fantasma olha todas as acoes de susto que ainda pode
fazer na casa, estima quanto susto cada uma vai dar (com o PREVISOR) e escolhe
a que da MAIS SUSTO POR UNIDADE DE ENERGIA. Depois vai ate o comodo e executa.

Os tres fantasmas usam exatamente esta mesma politica; so muda o previsor:
  - ingenuo : formula do T1, como se todo morador fosse normal
  - aprendiz: modelo treinado (modelos.prever_susto, da Lisiane)
  - oraculo : perfil verdadeiro do morador, sem ruido (limite superior)

Toda acao e executada pelo ambiente da Juliana (ambiente.aplicar), que aplica
as regras do T1, o perfil escondido e o ruido. O agente so DECIDE.

No esquema de agente com aprendizagem (Aula 10): o modelo da Lisiane e o
elemento de aprendizado; esta politica e o elemento de desempenho.

Uso basico:
    import random
    from ambiente import criar_cenario
    from agente import Agente

    casa = criar_cenario("desafiador", random.Random(1))
    resultado = Agente(casa, "aprendiz", random.Random(7)).rodar()
"""

from __future__ import annotations

import heapq
import random

from ambiente import (ALCANCE, CUSTO, ENERGIA_MAX, RECARGA, SUSTO_MAX, SUSTO_TREMOR,
                      Casa, acoes_possiveis, aplicar, estado_inicial, objetivo,
                      porta_aberta, pontos_susto)
from modelos import prever_susto


# ===========================================================================
# 1. Os tres previsores
#    Dado um morador, uma acao de susto, a distancia e se ele ja treme,
#    quantos pontos o fantasma ACHA que o morador vai receber?
# ===========================================================================

def previsor_ingenuo(casa: Casa, morador, acao: str, distancia: int, tremendo: bool) -> int:
    """Formula do T1, como se todos fossem normais (sem ruido)."""
    return pontos_susto(acao, distancia, tremendo, "normal", ruido=False)


def previsor_aprendiz(casa: Casa, morador, acao: str, distancia: int, tremendo: bool) -> int:
    """Pergunta ao modelo treinado, passando SO o que o fantasma consegue ver.

    O perfil nao e passado. A classe 4 significa "4 ou mais" e e usada como 4.
    """
    if distancia > ALCANCE:
        return 0
    return prever_susto({
        "acao": acao,
        "distancia": distancia,
        "tremendo": int(tremendo),
        "idade": morador.idade,
        "sozinho": int(morador.sozinho),
        "horario": casa.horario,      # o horario e da casa, igual para todos
    })


def previsor_oraculo(casa: Casa, morador, acao: str, distancia: int, tremendo: bool) -> int:
    """Trapaceia: le o perfil verdadeiro (sem o ruido, que ninguem preve)."""
    return pontos_susto(acao, distancia, tremendo, morador.perfil, ruido=False)


PREVISORES = {
    "ingenuo": previsor_ingenuo,
    "aprendiz": previsor_aprendiz,
    "oraculo": previsor_oraculo,
}

NOMES = {"ingenuo": "Ingênuo", "aprendiz": "Aprendiz", "oraculo": "Oráculo"}


# ===========================================================================
# 2. O agente
# ===========================================================================

class Agente:
    def __init__(self, casa: Casa, previsor: str = "ingenuo",
                 rng: random.Random | None = None, ruido: bool = True):
        self.casa = casa
        self.nome_previsor = previsor
        self.prever = PREVISORES[previsor]
        self.rng = rng or random.Random()
        self.ruido = ruido

        self.estado = estado_inicial(casa)
        self.custo_total = 0          # so cresce; o espelho nao o reduz (como no T1)
        self.n_acoes = 0
        self.log: list[str] = []      # acoes em linguagem natural (exemplo da secao 8.7)
        self.previsoes: list[tuple[int, int]] = []   # (previsto, real) por morador em cada susto

    # ------------------------------------------------------------- consultas

    def restantes(self):
        """Moradores que ainda nao fugiram."""
        return [m for m in self.casa.moradores if self.estado.susto(m.nome) < SUSTO_MAX]

    def obstaculos(self, de: str, para: str):
        """Moveis e portas fechadas que bloqueiam a passagem de -> para."""
        moveis = [mv for mv in self.casa.moveis
                  if (mv.de, mv.para) == (de, para) and ("removido", mv.id) not in self.estado.feitos]
        portas = [p for p in self.casa.portas
                  if (p.de, p.para) == (de, para) and not porta_aberta(self.casa, self.estado, p)]
        return moveis, portas

    def custo_passagem(self, de: str, para: str) -> int:
        moveis, portas = self.obstaculos(de, para)
        return CUSTO["mover"] + CUSTO["remover"] * len(moveis) + CUSTO["arrombar"] * len(portas)

    def caminhos(self):
        """Dijkstra (a mesma ideia da BCU do T1): custo minimo de energia para
        chegar a cada comodo, contando remover moveis e arrombar portas."""
        inicio = self.estado.comodo
        custo = {inicio: 0}
        anterior = {}
        fila = [(0, inicio)]
        while fila:
            c, atual = heapq.heappop(fila)
            if c > custo[atual]:
                continue
            for prox in self.casa.conexoes.get(atual, []):
                novo = c + self.custo_passagem(atual, prox)
                if novo < custo.get(prox, float("inf")):
                    custo[prox] = novo
                    anterior[prox] = atual
                    heapq.heappush(fila, (novo, prox))
        return custo, anterior

    def susto_previsto(self, acao: str, comodo_acao: str) -> int:
        """Soma do susto previsto nos moradores que ainda nao fugiram.
        Cada morador conta no maximo o que falta para ele fugir."""
        total = 0
        for m in self.restantes():
            d = self.casa.distancia(comodo_acao, m.comodo)
            if d is None:
                continue
            atual = self.estado.susto(m.nome)
            previsto = self.prever(self.casa, m, acao, d, atual >= SUSTO_TREMOR)
            total += min(previsto, SUSTO_MAX - atual)
        return total

    def no_alcance(self, comodo_acao: str) -> bool:
        """Algum morador restante esta a ate 2 passagens desse comodo?"""
        for m in self.restantes():
            d = self.casa.distancia(comodo_acao, m.comodo)
            if d is not None and d <= ALCANCE:
                return True
        return False

    def candidatos(self, custo_ate: dict[str, int]):
        """Acoes de susto ainda possiveis nos comodos alcancaveis:
        (tipo, alvo, comodo, custo total = caminho + acao)."""
        lista = []
        for comodo, custo_ir in custo_ate.items():
            if ("barulho", comodo) not in self.estado.feitos:      # um barulho por comodo
                lista.append(("barulho", comodo, comodo, custo_ir + CUSTO["barulho"]))
            for obj in self.casa.objetos:
                if obj.comodo == comodo and ("derrubado", obj.nome) not in self.estado.feitos:
                    lista.append(("derrubar", obj.nome, comodo, custo_ir + CUSTO["derrubar"]))
        return lista

    # ------------------------------------------------------------- execucao

    def executar(self, acao: tuple):
        """Executa UMA acao no ambiente real e registra no log."""
        antes = self.estado
        tipo = acao[0]

        # Antes de um susto, guarda o que o previsor esperava de cada morador
        # ao alcance, para comparar com o que acontece de verdade.
        esperado = {}
        if tipo in ("barulho", "derrubar"):
            for m in self.restantes():
                d = self.casa.distancia(antes.comodo, m.comodo)
                if d is not None and d <= ALCANCE:
                    esperado[m.nome] = self.prever(self.casa, m, tipo, d,
                                                   antes.susto(m.nome) >= SUSTO_TREMOR)

        self.estado, custo, ganhos = aplicar(self.casa, self.estado, acao, self.rng, self.ruido)
        for nome, prev in esperado.items():
            # previsto e real na mesma escala de classes (0 a 4, sendo 4 = "4 ou mais")
            self.previsoes.append((min(prev, 4), min(ganhos.get(nome, 0), 4)))
        self.custo_total += custo
        self.n_acoes += 1

        if tipo == "mover":
            texto = f"se move de {acao[1]} para {acao[2]}"
        elif tipo == "remover":
            texto = f"remove o {acao[1]}"
        elif tipo == "arrombar":
            texto = f"arromba a {acao[1]}"
        elif tipo == "usar":
            texto = f"usa o {acao[1]} (energia {antes.energia} -> {self.estado.energia})"
        else:
            o_que = "faz barulho" if tipo == "barulho" else f"derruba o {acao[1]}"
            if ganhos:
                efeitos = ", ".join(f"{nome} +{p} ({self.estado.susto(nome)})"
                                    for nome, p in sorted(ganhos.items()))
            else:
                efeitos = "ninguém se assustou"
            texto = f"{o_que} em {antes.comodo} -> {efeitos}"
        self.log.append(f"{texto} [energia {self.estado.energia}]")

    def espelho_aqui(self):
        for nome, comodo in self.casa.espelhos.items():
            if comodo == self.estado.comodo and ("usado", nome) not in self.estado.feitos:
                return nome
        return None

    def aproveitar_espelho(self):
        """Passando por um espelho com energia <= 5, usa (a recarga e inteira)."""
        esp = self.espelho_aqui()
        if esp and self.estado.energia <= ENERGIA_MAX - RECARGA:
            self.executar(("usar", esp))

    def ir_ate(self, destino: str, anterior: dict[str, str]):
        """Segue o caminho mais barato, removendo moveis e arrombando portas."""
        caminho = []
        c = destino
        while c != self.estado.comodo:
            caminho.append(c)
            c = anterior[c]
        caminho.reverse()

        for prox in caminho:
            self.aproveitar_espelho()
            moveis, portas = self.obstaculos(self.estado.comodo, prox)
            for mv in moveis:
                self.executar(("remover", mv.id))
            for p in portas:
                self.executar(("arrombar", p.id))
            self.executar(("mover", self.estado.comodo, prox))
        self.aproveitar_espelho()

    # ------------------------------------------------------------- politica

    def objeto_especial_aqui(self):
        """Objeto especial no comodo atual que abre uma porta ainda fechada.
        Derruba-lo custa 2, contra 6 de arrombar a porta (regra do T1)."""
        for obj in self.casa.objetos:
            if (obj.abre and obj.comodo == self.estado.comodo
                    and ("derrubado", obj.nome) not in self.estado.feitos):
                porta = next((p for p in self.casa.portas if p.id == obj.abre), None)
                if porta and not porta_aberta(self.casa, self.estado, porta):
                    return obj.nome
        return None

    def passo(self) -> bool:
        """Escolhe e executa UMA decisao. Devolve False se nao ha mais o que fazer."""
        # Atalho: abrir a porta pelo objeto especial, se ele estiver aqui
        obj = self.objeto_especial_aqui()
        if obj and ("derrubar", obj) in acoes_possiveis(self.casa, self.estado):
            self.executar(("derrubar", obj))
            return True

        energia = self.estado.energia
        custo_ate, anterior = self.caminhos()

        # Passos 1 a 3: lista as acoes, preve o susto e calcula o custo
        avaliadas = [(self.susto_previsto(tipo, comodo), tipo, alvo, comodo, custo)
                     for tipo, alvo, comodo, custo in self.candidatos(custo_ate)]
        uteis = [a for a in avaliadas if a[0] > 0]

        if not uteis:
            # Nada parece util: tenta a mais barata que ainda alcanca alguem
            # (o previsor pode estar errando para menos)
            reserva = sorted((a for a in avaliadas
                              if self.no_alcance(a[3]) and a[4] <= energia),
                             key=lambda a: a[4])
            if not reserva:
                return False
            escolhida = reserva[0]
        else:
            # Passo 4: maior susto previsto / custo
            escolhida = max(uteis, key=lambda a: a[0] / a[4])

            # Passo 5: sem energia para a melhor? recarrega no espelho antes
            if escolhida[4] > energia:
                espelhos = sorted((custo_ate[comodo], nome, comodo)
                                  for nome, comodo in self.casa.espelhos.items()
                                  if ("usado", nome) not in self.estado.feitos
                                  and comodo in custo_ate and custo_ate[comodo] <= energia
                                  and energia < ENERGIA_MAX)
                if espelhos:
                    _, nome, comodo = espelhos[0]
                    self.ir_ate(comodo, anterior)
                    if ("usar", nome) in acoes_possiveis(self.casa, self.estado):
                        self.executar(("usar", nome))
                    return True
                pagaveis = [a for a in uteis if a[4] <= energia]
                if not pagaveis:
                    return False
                escolhida = max(pagaveis, key=lambda a: a[0] / a[4])

        _, tipo, alvo, comodo, _ = escolhida
        self.ir_ate(comodo, anterior)
        self.executar((tipo, alvo))
        return True

    def rodar(self, limite: int = 200) -> dict:
        """Passo 6: para quando todos fogem (sucesso) ou nao ha acao (fracasso)."""
        for _ in range(limite):
            if objetivo(self.estado) or not self.passo():
                break
        sucesso = objetivo(self.estado)
        self.log.append("SUCESSO: todos fugiram" if sucesso
                        else "FRACASSO: não há mais ação possível")
        return {"sucesso": sucesso, "energia_gasta": self.custo_total,
                "acoes": self.n_acoes, "log": self.log, "previsoes": self.previsoes}


if __name__ == "__main__":
    # Conferencia com o T1: todos normais e sem ruido -> custos 8 e 14, impossivel falha
    from ambiente import criar_cenario
    normais = {"simples": {"maria": "normal"},
               "desafiador": {"ana": "normal", "bruno": "normal"},
               "impossivel": {"joao": "normal"}}
    for nome, perfis in normais.items():
        casa = criar_cenario(nome, random.Random(0), perfis=perfis,
                             idades={m: "adulto" for m in perfis}, horario="noite")
        r = Agente(casa, "ingenuo", ruido=False).rodar()
        print(f"\n== {nome}: sucesso={r['sucesso']} energia gasta={r['energia_gasta']}")
        for linha in r["log"]:
            print("  -", linha)
