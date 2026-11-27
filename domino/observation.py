"""Somente informação própria ou pública; assentos relativos ao observador."""
import math
import numpy as np

from .game import Game, N_ACTIONS

HISTORY_LENGTH = 12
HISTORY_WIDTH = 4 + 4 + 28 + 2
# mão, pedras por jogador, ausências, cabeças, contagens, placar, contexto,
# dorme anunciado, carro anunciado, 12 eventos públicos, máscara.
FEATURE_SIZE = 28 + 112 + 28 + 14 + 4 + 2 + 12 + 28 + 28 + HISTORY_LENGTH * HISTORY_WIDTH
OBS_SIZE = FEATURE_SIZE + N_ACTIONS
KINDS = {"play": 0, "pass": 1, "cede": 2, "announce": 3}


def observe(game: Game, seat: int) -> np.ndarray:
    obs = np.zeros(OBS_SIZE, dtype=np.float32)
    obs[list(game.hands[seat])] = 1
    cursor = 28
    for tile, owner in enumerate(game.played_by):
        if owner >= 0:
            obs[cursor + ((owner - seat) % 4) * 28 + tile] = 1
    cursor += 112
    for relative in range(4):
        obs[cursor + relative * 7:cursor + (relative + 1) * 7] = game.absent[(seat + relative) % 4]
    cursor += 28
    if game.heads is not None:
        obs[cursor + game.heads[0]] = 1
        obs[cursor + 7 + game.heads[1]] = 1
    cursor += 14
    obs[cursor:cursor + 4] = [len(game.hands[(seat + i) % 4]) / 6 for i in range(4)]
    cursor += 4
    obs[cursor:cursor + 2] = [game.scores[seat % 2] / game.target,
                             game.scores[1 - seat % 2] / game.target]
    cursor += 2
    # Multiplicadores >=8 são equivalentes estrategicamente com alvo 6.
    obs[cursor] = min(math.log2(game.multiplier), 16) / 16
    obs[cursor + 1] = game.passes / 4
    obs[cursor + 2] = game.cessions / 2
    obs[cursor + 3 + ["five", "forced", "open", "play"].index(game.phase)] = 1
    obs[cursor + 7 + (game.actor - seat) % 4] = 1
    obs[cursor + 11] = float(game.opening_team == seat % 2)
    cursor += 12
    if game.public_sleep:
        obs[cursor + np.fromiter(game.public_sleep, dtype=np.int64)] = 1
    cursor += 28
    # O carro anunciado é público, mesmo antes de ser colocado na mesa.
    if game.forced_tile >= 0:
        obs[cursor + game.forced_tile] = 1
    cursor += 28
    for index, event in enumerate(game.history[-HISTORY_LENGTH:]):
        start = cursor + index * HISTORY_WIDTH
        obs[start + (event.player - seat) % 4] = 1
        obs[start + 4 + KINDS[event.kind]] = 1
        if event.tile >= 0:
            obs[start + 8 + event.tile] = 1
        if event.side >= 0:
            obs[start + 36 + event.side] = 1
    if seat == game.actor and not game.finished:
        obs[-N_ACTIONS:][game.legal_actions()] = 1
    return obs
