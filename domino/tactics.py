"""Contagem, crenças aproximadas e features táticas exclusivamente públicas.

Nenhuma função deste módulo (exceto `privileged_state` e `belief_targets`,
usadas exclusivamente no crítico/auxiliar de treino) consulta mãos ocultas.
"""
from __future__ import annotations

import numpy as np

from .game import CEDE, KEEP, N_ACTIONS, REDEAL, TILES, finish_kind

INCIDENCE = np.array([[int(n in tile) for n in range(7)] for tile in TILES], dtype=np.float32)
INCIDENCE_BOOL = INCIDENCE > 0.5
TILE_A = np.array([a for a, _ in TILES], dtype=np.int64)
TILE_B = np.array([b for _, b in TILES], dtype=np.int64)
PIPS = np.array([a + b for a, b in TILES], dtype=np.float32)
DOUBLES = np.array([a == b for a, b in TILES], dtype=bool)
DOUBLE_IDS = np.flatnonzero(DOUBLES)

# Máscara pré-computada (7, 7, 28): quais pedras encaixam no par de cabeças (h0, h1).
HEAD_FITS = np.zeros((7, 7, 28), dtype=bool)
for _h0 in range(7):
    for _h1 in range(7):
        HEAD_FITS[_h0, _h1] = INCIDENCE_BOOL[:, _h0] | INCIDENCE_BOOL[:, _h1]
HEAD_FITS_F = HEAD_FITS.astype(np.float32)

ACTION_FEATURES = 30
SUMMARY_FEATURES = 24


def public_belief(obs: np.ndarray, iterations: int = 5) -> np.ndarray:
    """Marginais aproximadas por ajuste de capacidades (Sinkhorn/IPFP).

    Colunas: próximo adversário (rel 1), parceiro (rel 2), adversário anterior (rel 3), dorme.
    Usa exclusivamente informação pública presente em `obs`.
    """
    own = obs[:28] > 0.5
    played = obs[28:140].reshape(4, 28).any(0)
    absent = obs[140:168].reshape(4, 7) > 0.5
    sleep = obs[200:228] > 0.5
    unknown = ~(own | played)
    ids = np.flatnonzero(unknown)
    result = np.zeros((28, 4), dtype=np.float32)
    n_ids = len(ids)
    if n_ids == 0:
        return result
    capacities = np.array([
        round(float(obs[183]) * 6.0),
        round(float(obs[184]) * 6.0),
        round(float(obs[185]) * 6.0),
        4.0,
    ], dtype=np.float32)
    inc_ids = INCIDENCE_BOOL[ids]
    weights = np.ones((n_ids, 4), dtype=np.float32)
    weights[:, 0] = ~(inc_ids & absent[1]).any(1)
    weights[:, 1] = ~(inc_ids & absent[2]).any(1)
    weights[:, 2] = ~(inc_ids & absent[3]).any(1)
    if sleep.any():
        weights[sleep[ids], :3] = 0.0
    zero_rows = weights.sum(1) <= 0.0
    if zero_rows.any():
        weights[zero_rows, 3] = 1.0
    for _ in range(iterations):
        col_sum = weights.sum(0)
        weights *= (capacities / np.maximum(col_sum, 1e-12))[None, :]
        row_sum = weights.sum(1, keepdims=True)
        weights /= np.maximum(row_sum, 1e-12)
    result[ids] = weights
    return result


def public_features(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Descritores públicos do estado e de cada ação legal.

    Retorna `(summary[24], features[60, 30])`.
    """
    legal = np.flatnonzero(obs[-N_ACTIONS:] > 0.5)
    hand = obs[:28] > 0.5
    hand_f = hand.astype(np.float32)
    played_by = obs[28:140].reshape(4, 28) > 0.5
    played = played_by.any(0)
    absent = obs[140:168].reshape(4, 7) > 0.5
    heads_raw = obs[168:182].reshape(2, 7)
    heads = (int(heads_raw[0].argmax()), int(heads_raw[1].argmax())) if heads_raw.any() else None
    c0 = float(round(float(obs[182]) * 6.0))
    c1 = float(round(float(obs[183]) * 6.0))
    c2 = float(round(float(obs[184]) * 6.0))
    c3 = float(round(float(obs[185]) * 6.0))
    own_counts = hand_f @ INCIDENCE
    unplayed_f = (~(played | hand)).astype(np.float32)
    unknown_counts = unplayed_f @ INCIDENCE
    belief = public_belief(obs)
    hand_pips = float(hand_f @ PIPS)
    hand_doubles_mask = hand[DOUBLE_IDS]
    hand_doubles = float(hand_doubles_mask.sum())
    max_suit = float(own_counts.max()) if hand.any() else 0.0
    score_own = float(obs[186])
    score_opp = float(obs[187])
    mult_norm = float(obs[188])
    passes_norm = float(obs[189])
    cessions_norm = float(obs[190])
    partner_played_suits = played_by[2].astype(np.float32) @ INCIDENCE

    summary = np.empty(SUMMARY_FEATURES, dtype=np.float32)
    summary[0:7] = own_counts / 6.0
    summary[7:14] = unknown_counts / 7.0
    summary[14] = hand_pips / 72.0
    summary[15] = hand_doubles / 6.0
    summary[16] = c2 / 6.0
    summary[17] = min(c1, c3) / 6.0
    summary[18] = 1.0 - score_own
    summary[19] = 1.0 - score_opp
    summary[20] = max_suit / 6.0
    summary[21] = mult_norm
    summary[22] = passes_norm
    summary[23] = cessions_norm

    features = np.zeros((N_ACTIONS, ACTION_FEATURES), dtype=np.float32)
    expected_pips = PIPS @ belief[:, :3]
    ep0, ep1, ep2 = float(expected_pips[0]) / 72.0, float(expected_pips[1]) / 72.0, float(expected_pips[2]) / 72.0
    min_opp_exp = float(min(expected_pips[0], expected_pips[2]))
    multiplier = 1 << int(round(mult_norm * 16.0))
    own_pts = score_own * 6.0
    hand_size = float(hand_f.sum())

    # Pré-computa log(1 - belief) uma única vez para substituir np.prod por produto escalar.
    log1m = np.log(np.clip(1.0 - belief[:, :3], 1e-12, 1.0))

    for action in legal:
        act_i = int(action)
        f = features[act_i]
        if act_i >= 56:
            f[0] = c0 / 6.0
            f[1] = hand_pips / 72.0
            f[2] = hand_doubles / 6.0
            f[10] = c1 / 6.0
            f[11] = c2 / 6.0
            f[12] = c3 / 6.0
            f[15] = ep0
            f[16] = ep1
            f[17] = ep2
            f[18] = 1.0 if act_i == CEDE else 0.0
            f[19] = 1.0 if act_i == REDEAL else 0.0
            f[20] = max_suit / 6.0
            f[21] = cessions_norm
            f[22] = score_own - score_opp
            f[23] = mult_norm
            f[24] = 1.0 if act_i == KEEP else 0.0
            continue

        tile = act_i >> 1
        side = act_i & 1
        a = int(TILE_A[tile])
        b = int(TILE_B[tile])
        is_dbl = (a == b)
        rem_count = hand_size - 1.0
        rem_pips = hand_pips - float(PIPS[tile])
        rem_doubles = hand_doubles - (1.0 if is_dbl else 0.0)

        if heads is None:
            h0, h1 = a, b
            exposed = a
        else:
            head = heads[side]
            exposed = b if a == head else a
            h0, h1 = (exposed, heads[1]) if side == 0 else (heads[0], exposed)

        fits_f = HEAD_FITS_F[h0, h1]
        remain_counts = own_counts.copy()
        remain_counts[a] -= 1.0
        if not is_dbl:
            remain_counts[b] -= 1.0

        p_pass = np.exp(fits_f @ log1m)
        ex0 = 1.0 if (absent[1, h0] and absent[1, h1]) else 0.0
        ex1 = 1.0 if (absent[2, h0] and absent[2, h1]) else 0.0
        ex2 = 1.0 if (absent[3, h0] and absent[3, h1]) else 0.0
        if ex0 > 0.5:
            p_pass[0] = 1.0
        if ex1 > 0.5:
            p_pass[1] = 1.0
        if ex2 > 0.5:
            p_pass[2] = 1.0

        # Carros secos restantes (checando somente os 7 carros em vez das 28 pedras).
        stranded_cnt = 0
        for d_idx in range(7):
            if hand_doubles_mask[d_idx] and DOUBLE_IDS[d_idx] != tile and remain_counts[d_idx] <= 1.0:
                stranded_cnt += 1

        finishing = (rem_count == 0.0)
        points = finish_kind(tile, heads)[1] if (finishing and heads is not None) else 1
        match_win = finishing and (own_pts + multiplier * points >= 6.0 - 1e-5)

        c_h0 = float(remain_counts[h0])
        c_h1 = float(remain_counts[h1])
        min_head = min(c_h0, c_h1) if h0 != h1 else c_h0
        covers_both = 1.0 if (c_h0 > 0.0 and c_h1 > 0.0) else 0.0
        rem_fits = float(fits_f @ hand_f) - float(fits_f[tile])
        unk_fits = float(fits_f @ unplayed_f)
        closes_now = 1.0 if (not finishing and unk_fits == 0.0 and rem_fits == 0.0) else 0.0
        close_margin = ((min_opp_exp - rem_pips) / 72.0) if closes_now > 0.5 else 0.0
        partner_suit_signal = float(partner_played_suits[exposed]) / 4.0
        opp1_abs_exp = 1.0 if absent[1, exposed] else 0.0
        partner_abs_exp = 1.0 if absent[2, exposed] else 0.0

        f[0] = rem_count / 6.0
        f[1] = rem_pips / 72.0
        f[2] = rem_doubles / 6.0
        f[3] = c_h0 / 6.0
        f[4] = c_h1 / 6.0
        f[5] = rem_fits / 6.0
        f[6] = stranded_cnt / 6.0
        f[7] = float(p_pass[0])
        f[8] = float(p_pass[1])
        f[9] = float(p_pass[2])
        f[10] = c1 / 6.0
        f[11] = c2 / 6.0
        f[12] = c3 / 6.0
        f[13] = (points / 4.0) if finishing else 0.0
        f[14] = 1.0 if match_win else 0.0
        f[15] = ep0
        f[16] = ep1
        f[17] = ep2
        f[20] = min_head / 6.0
        f[21] = covers_both
        f[22] = closes_now
        f[23] = close_margin
        f[24] = 1.0 if is_dbl else 0.0
        f[25] = ex0
        f[26] = ex1
        f[27] = ex2
        f[28] = unk_fits / 13.0
        f[29] = partner_suit_signal + 0.5 * opp1_abs_exp - 0.5 * partner_abs_exp

    return summary, features


def tactical_choices(obs: np.ndarray) -> np.ndarray:
    """Heurística tática exclusivamente pública, calibrada para superar `counts`."""
    legal = np.flatnonzero(obs[-N_ACTIONS:] > 0.5)
    if len(legal) == 1:
        return legal
    if REDEAL in legal:
        return np.array([REDEAL])

    hand = obs[:28] > 0.5
    own_counts = (hand.astype(np.float32) @ INCIDENCE)
    heads_raw = obs[168:182].reshape(2, 7)
    is_opening = not heads_raw.any()
    summary, features = public_features(obs)

    if is_opening and CEDE in legal:
        max_suit = float(own_counts.max())
        doubles = int(hand[DOUBLE_IDS].sum())
        cessions = int(round(float(obs[190]) * 2.0))
        if cessions == 0 and max_suit <= 2 and doubles <= 1:
            return np.array([CEDE])
        if cessions == 1 and max_suit <= 1:
            return np.array([CEDE])

    values = np.full(N_ACTIONS, -np.inf, dtype=np.float64)
    for action in legal:
        act_i = int(action)
        if act_i == CEDE:
            values[act_i] = -1e6
            continue
        if act_i >= 56:
            values[act_i] = 0.0
            continue
        f = features[act_i]
        if f[14] > 0.5:
            values[act_i] = 1000.0
            continue
        if f[0] == 0.0:
            values[act_i] = 100.0 + 10.0 * f[13]
            continue

        tile = act_i >> 1
        a, b = int(TILE_A[tile]), int(TILE_B[tile])
        pips_played = (a + b) / 12.0

        if is_opening:
            suit_strength = own_counts[a] + (own_counts[b] if b != a else own_counts[a])
            double_bonus = 0.65 if (a == b and own_counts[a] >= 2) else (-0.4 if a == b else 0.0)
            values[act_i] = (
                1.2 * suit_strength
                + 0.45 * pips_played
                + double_bonus
                - 1.2 * f[6]
            )
            continue

        own_flex = 2.6 * f[5] + 1.4 * f[20] + 0.55 * f[21] + 0.9 * (f[3] + f[4])
        tile_mgmt = 0.50 * pips_played + 0.35 * f[24] - 1.6 * f[6]
        opp1_urg = 0.8 + 1.4 * (1.0 - f[10])
        partner_urg = 0.7 + 1.6 * (1.0 - f[11]) if f[0] > 1.0 / 6.0 else 0.25
        opp2_urg = 0.5 + 1.0 * (1.0 - f[12])
        pass_pressure = (
            opp1_urg * (0.75 * f[7] + 0.65 * f[25])
            - partner_urg * (0.65 * f[8] + 0.60 * f[26])
            + opp2_urg * (0.50 * f[9] + 0.45 * f[27])
        )
        close_term = 0.0
        if f[22] > 0.5:
            close_term = 6.0 if f[23] > 0.03 else -8.0

        values[act_i] = own_flex + tile_mgmt + pass_pressure + close_term + 0.15 * f[29]

    best = values[legal].max()
    return legal[np.isclose(values[legal], best, atol=1e-7, rtol=0.0)]


def privileged_state(game, seat: int) -> np.ndarray:
    """Entrada exclusiva do crítico: mãos relativas e dorme. Nunca vai ao ator."""
    result = np.zeros(140, dtype=np.float32)
    for relative in range(4):
        hand = sorted(game.hands[(seat + relative) % 4])
        if hand:
            result[relative * 28 + np.array(hand, dtype=int)] = 1.0
    if game.sleep:
        result[112 + np.array(sorted(game.sleep), dtype=int)] = 1.0
    return result


def belief_targets(game, seat: int) -> np.ndarray:
    """Alvo auxiliar de treino: presença de cada naipe (0..6) nos outros 3 assentos."""
    out = np.zeros((3, 7), dtype=np.float32)
    for idx, relative in enumerate((1, 2, 3)):
        hand = list(game.hands[(seat + relative) % 4])
        if hand:
            out[idx] = (INCIDENCE[hand].sum(0) > 0).astype(np.float32)
    return out
