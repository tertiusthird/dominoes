"""Tabela de equidade de partida W(placar, multiplicador, saída) com atualização dinâmica.

A tabela W estima P(vencer a partida | placar, multiplicador, direito de saída)
resolvendo o sistema de Bellman sobre os estados de placar (< 300 estados).

IMPORTANTE: W é uma aproximação dependente da distribuição de resultados de mão
dos jogadores atuais (inicialmente calibrada com `counts` vs `counts`). A classe
`MatchEquityEstimator` permite atualizar periodicamente essas transições a partir
das partidas da própria política e medir sua calibração (Brier score e viés)
contra os desfechos reais das partidas.

Com v(s) = 2*W(s) - 1 in [-1, 1], a recompensa de cada mão é:
    r_hand = v(s_depois) - v(s_antes)
Isso troca variância dos embaralhamentos futuros por erro de estimativa de W,
permitindo medir explicitamente a calibração ao longo do treino.
"""
from __future__ import annotations

import math
import numpy as np

# Prior inicial medido em 28.849 mãos de `counts` vs `counts` (seed 500000+).
FORCED_BASE_PROBS = (0.815874, 0.128088, 0.034309, 0.008234)
FORCED_TIE_PROB = 1.0 - sum(FORCED_BASE_PROBS)

# Em mãos abertas, a dupla com direito de saída vence ~59,24% vs ~39,48% da outra.
OPENED_OPENER_PROBS = (0.485231, 0.078278, 0.023573, 0.005311)
OPENED_OTHER_PROBS = (0.322915, 0.055358, 0.013441, 0.003105)
OPENED_TIE_PROB = 1.0 - sum(OPENED_OPENER_PROBS) - sum(OPENED_OTHER_PROBS)


def solve_equity_table(
    target: int = 6,
    forced_base: tuple[float, ...] = FORCED_BASE_PROBS,
    forced_tie: float = FORCED_TIE_PROB,
    opened_opener: tuple[float, ...] = OPENED_OPENER_PROBS,
    opened_other: tuple[float, ...] = OPENED_OTHER_PROBS,
    opened_tie: float = OPENED_TIE_PROB,
    tol: float = 1e-11,
    max_iter: int = 500,
) -> np.ndarray:
    """Resolve W[own_score, opp_score, mult_exp, opener] por iteração de valor.

    Índices:
      - own_score: 0 .. target - 1
      - opp_score: 0 .. target - 1
      - mult_exp: 0..max_exp onde multiplier = 2**mult_exp (clampado onde 2**e >= target)
      - opener: 0 = forced/empate, 1 = própria dupla abre, 2 = adversário abre
    """
    max_exp = max(1, int(math.ceil(math.log2(max(2, target)))))
    table = np.full((target, target, max_exp + 1, 3), 0.5, dtype=np.float64)

    def lookup(own: int, opp: int, exp: int, opener: int) -> float:
        if own >= target:
            return 1.0
        if opp >= target:
            return 0.0
        return float(table[own, opp, min(exp, max_exp), opener])

    for _ in range(max_iter):
        updated = np.empty_like(table)
        for own in range(target):
            for opp in range(target):
                for exp in range(max_exp + 1):
                    mult = 1 << exp
                    next_tie_exp = min(exp + 1, max_exp)
                    # opener == 0 (forced/symmetrical)
                    val0 = forced_tie * lookup(own, opp, next_tie_exp, 0)
                    for pts, prob in enumerate(forced_base, start=1):
                        delta = pts * mult
                        val0 += 0.5 * prob * lookup(own + delta, opp, 0, 1)
                        val0 += 0.5 * prob * lookup(own, opp + delta, 0, 2)
                    updated[own, opp, exp, 0] = val0

                    # opener == 1 (own team opens)
                    val1 = opened_tie * lookup(own, opp, next_tie_exp, 0)
                    for pts, prob in enumerate(opened_opener, start=1):
                        val1 += prob * lookup(own + pts * mult, opp, 0, 1)
                    for pts, prob in enumerate(opened_other, start=1):
                        val1 += prob * lookup(own, opp + pts * mult, 0, 2)
                    updated[own, opp, exp, 1] = val1

                    # opener == 2 (opp team opens)
                    val2 = opened_tie * lookup(own, opp, next_tie_exp, 0)
                    for pts, prob in enumerate(opened_other, start=1):
                        val2 += prob * lookup(own + pts * mult, opp, 0, 1)
                    for pts, prob in enumerate(opened_opener, start=1):
                        val2 += prob * lookup(own, opp + pts * mult, 0, 2)
                    updated[own, opp, exp, 2] = val2

        diff = float(np.max(np.abs(updated - table)))
        table = updated
        if diff < tol:
            break
    return table


EQUITY_TABLE_6 = solve_equity_table(target=6)


def match_equity(
    own_score: int,
    opp_score: int,
    multiplier: int,
    opening_team: int | None,
    team: int,
    target: int = 6,
    table: np.ndarray | None = None,
) -> float:
    """Retorna a probabilidade estimada de vitória W in [0, 1] da dupla `team`."""
    if own_score >= target:
        return 1.0
    if opp_score >= target:
        return 0.0
    if table is None:
        table = EQUITY_TABLE_6 if target == 6 else solve_equity_table(target=target)
    max_exp = table.shape[2] - 1
    exp = min(int(round(math.log2(max(1, multiplier)))), max_exp)
    if opening_team is None:
        opener = 0
    elif opening_team == team:
        opener = 1
    else:
        opener = 2
    return float(table[own_score, opp_score, exp, opener])


def game_equity(game, team: int, table: np.ndarray | None = None) -> float:
    """Equidade W in [0, 1] do estado atual do `Game` para a dupla `team`."""
    if game.finished:
        return 1.0 if game.winner == team else 0.0
    return match_equity(
        game.scores[team],
        game.scores[1 - team],
        game.multiplier,
        game.opening_team,
        team,
        target=game.target,
        table=table,
    )


def score_snapshot(game) -> tuple[int, int, int, int | None, bool, int | None, int]:
    """Snapshot leve do placar/contexto antes ou depois de uma mão."""
    return (
        game.scores[0],
        game.scores[1],
        game.multiplier,
        game.opening_team,
        game.finished,
        game.winner,
        game.target,
    )


def snapshot_value(snapshot: tuple, team: int, table: np.ndarray | None = None) -> float:
    """Valor v(s) = 2*W(s) - 1 in [-1, 1] para a dupla `team`."""
    s0, s1, mult, opening_team, finished, winner, target = snapshot
    if finished:
        return 1.0 if winner == team else -1.0
    own = s0 if team == 0 else s1
    opp = s1 if team == 0 else s0
    return 2.0 * match_equity(own, opp, mult, opening_team, team, target=target, table=table) - 1.0


def hand_equity_reward(before: tuple, after: tuple, team: int, table: np.ndarray | None = None) -> float:
    """Recompensa da mão: v(s_depois) - v(s_antes)."""
    return snapshot_value(after, team, table=table) - snapshot_value(before, team, table=table)


class MatchEquityEstimator:
    """Estimador dinâmico de W(placar, mult, saída) atualizado pelas mãos reais do treino.

    Mantém contagens exponencialmente decaídas (com suavização pelo prior inicial)
    das probabilidades de 1/2/3/4 pontos e empate em mãos forçadas vs abertas,
    recalcula W periodicamente e monitora calibração (Brier score e viés) contra
    os resultados reais das partidas.
    """

    def __init__(self, target: int = 6, prior_weight: float = 200.0, decay: float = 0.9995):
        self.target = target
        self.prior_weight = float(prior_weight)
        self.decay = float(decay)
        # Contagens [base1, base2, base3, base4, tie] para forced (simétrico)
        self.forced_prior = np.array([*FORCED_BASE_PROBS, FORCED_TIE_PROB], dtype=np.float64) * prior_weight
        # Contagens [op1..4, oth1..4, tie] para opened (assimetria de quem abre)
        self.opened_prior = np.array([*OPENED_OPENER_PROBS, *OPENED_OTHER_PROBS, OPENED_TIE_PROB], dtype=np.float64) * prior_weight
        self.forced_counts = np.zeros(5, dtype=np.float64)
        self.opened_counts = np.zeros(9, dtype=np.float64)
        self.hands_observed = 0
        self.updates = 0
        self.table = EQUITY_TABLE_6.copy() if target == 6 else solve_equity_table(target=target)
        # Buffer recente para verificar calibração de W vs resultado real da partida.
        self._calib_preds: list[float] = []
        self._calib_outcomes: list[float] = []

    def value(self, snapshot: tuple, team: int) -> float:
        return snapshot_value(snapshot, team, table=self.table)

    def equity(self, snapshot: tuple, team: int) -> float:
        s0, s1, mult, opening_team, finished, winner, target = snapshot
        if finished:
            return 1.0 if winner == team else 0.0
        own = s0 if team == 0 else s1
        opp = s1 if team == 0 else s0
        return match_equity(own, opp, mult, opening_team, team, target=target, table=self.table)

    def hand_reward(self, before: tuple, after: tuple, team: int) -> float:
        return self.value(after, team) - self.value(before, team)

    def observe_hand(self, before: tuple, result: dict, team: int, match_won: bool | None = None):
        """Registra uma mão concluída (sempre a partir de eventos públicos)."""
        opening_team = before[3]
        kind = result.get("kind")
        base = int(result.get("base", 1))
        base_idx = min(max(base, 1), 4) - 1
        # Aplica decaimento suave para que estatísticas reflitam a política atual.
        if self.hands_observed > 0 and self.hands_observed % 256 == 0:
            factor = self.decay ** 256
            self.forced_counts *= factor
            self.opened_counts *= factor
        if opening_team is None:
            if kind == "tie":
                self.forced_counts[4] += 1.0
            else:
                self.forced_counts[base_idx] += 1.0
        else:
            if kind == "tie":
                self.opened_counts[8] += 1.0
            elif result.get("team") == opening_team:
                self.opened_counts[base_idx] += 1.0
            else:
                self.opened_counts[4 + base_idx] += 1.0
        self.hands_observed += 1
        if match_won is not None:
            pred = self.equity(before, team)
            self._calib_preds.append(pred)
            self._calib_outcomes.append(1.0 if match_won else 0.0)
            if len(self._calib_preds) > 8192:
                self._calib_preds = self._calib_preds[-4096:]
                self._calib_outcomes = self._calib_outcomes[-4096:]

    def recompute(self) -> dict[str, float]:
        """Recalcula W combinando prior + observações recentes e retorna métricas de calibração."""
        f_tot = self.forced_prior + self.forced_counts
        f_probs = f_tot / f_tot.sum()
        o_tot = self.opened_prior + self.opened_counts
        o_probs = o_tot / o_tot.sum()
        old_table = self.table
        self.table = solve_equity_table(
            target=self.target,
            forced_base=tuple(f_probs[:4]),
            forced_tie=float(f_probs[4]),
            opened_opener=tuple(o_probs[:4]),
            opened_other=tuple(o_probs[4:8]),
            opened_tie=float(o_probs[8]),
        )
        self.updates += 1
        max_delta = float(np.max(np.abs(self.table - old_table)))
        metrics = {
            "equity/max_table_delta": max_delta,
            "equity/opener_win_prob": float(o_probs[:4].sum()),
            "equity/hands_observed": float(self.hands_observed),
        }
        metrics.update(self.calibration_metrics())
        return metrics

    def calibration_metrics(self) -> dict[str, float]:
        if not self._calib_preds:
            return {"equity/brier": 0.25, "equity/bias": 0.0}
        preds = np.asarray(self._calib_preds, dtype=np.float64)
        outs = np.asarray(self._calib_outcomes, dtype=np.float64)
        return {
            "equity/brier": float(np.mean((preds - outs) ** 2)),
            "equity/bias": float(np.mean(preds - outs)),
        }

    def state_dict(self) -> dict:
        return {
            "target": self.target,
            "prior_weight": self.prior_weight,
            "decay": self.decay,
            "forced_counts": self.forced_counts.tolist(),
            "opened_counts": self.opened_counts.tolist(),
            "hands_observed": self.hands_observed,
            "updates": self.updates,
            "table": self.table.tolist(),
        }

    def load_state_dict(self, state: dict):
        self.target = int(state.get("target", self.target))
        self.prior_weight = float(state.get("prior_weight", self.prior_weight))
        self.decay = float(state.get("decay", self.decay))
        self.forced_counts = np.asarray(state["forced_counts"], dtype=np.float64)
        self.opened_counts = np.asarray(state["opened_counts"], dtype=np.float64)
        self.hands_observed = int(state.get("hands_observed", 0))
        self.updates = int(state.get("updates", 0))
        self.table = np.asarray(state["table"], dtype=np.float64)
