"""Professor de finais por simulações de distribuições compatíveis com os passes.

Amostragem por emparelhamento aleatório é uma aproximação, não um posterior
uniforme exato. Todas as ações candidatas usam as mesmas amostras. Os jogadores
dos rollouts usam counts, consultando somente suas próprias mãos simuladas.
"""
import copy
from functools import lru_cache
import zlib

import numpy as np

from .game import Game, TILES
from .tactics import INCIDENCE


def sample_hands(obs, rng):
    own = set(np.flatnonzero(obs[:28]))
    played = set(np.flatnonzero(obs[28:140].reshape(4, 28).sum(0)))
    unknown = sorted(set(range(28)) - own - played)
    absent = obs[140:168].reshape(4, 7).astype(bool)
    known_sleep = set(np.flatnonzero(obs[200:228]))
    sizes = np.rint(obs[182:186] * 6).astype(int)
    slots = [seat for seat in (1, 2, 3) for _ in range(sizes[seat])] + [4] * 4
    if len(slots) != len(unknown):
        raise ValueError("Contagem pública inconsistente")
    allowed = {}
    for tile in unknown:
        allowed[tile] = [j for j, seat in enumerate(slots) if seat == 4 or
                         (tile not in known_sleep and not (INCIDENCE[tile].astype(bool) & absent[seat]).any())]
        rng.shuffle(allowed[tile])
    assigned = [-1] * len(slots)

    def place(tile, seen):
        for slot in allowed[tile]:
            if slot not in seen:
                seen.add(slot)
                if assigned[slot] == -1 or place(assigned[slot], seen):
                    assigned[slot] = tile
                    return True
        return False

    order = list(rng.permutation(unknown))
    order.sort(key=lambda tile: len(allowed[tile]))
    for tile in order:
        if not place(tile, set()):
            raise ValueError("Não existe distribuição compatível com a informação pública")
    groups = [own, set(), set(), set(), set()]
    for slot, tile in enumerate(assigned):
        groups[slots[slot]].add(int(tile))
    return groups[:4], groups[4]


@lru_cache(maxsize=4096)
def match_value(ours, theirs, multiplier=1):
    """Aproximação de vitória futura: mãos simétricas, distribuição fixa de pontos."""
    if ours >= 6:
        return 1.
    if theirs >= 6:
        return -1.
    multiplier = min(multiplier, 8)
    weights = (.81, .14, .04, .01)
    return sum(.5 * weight * (match_value(ours + points * multiplier, theirs) +
                              match_value(ours, theirs + points * multiplier))
               for points, weight in enumerate(weights, 1))


def quick_counts(game):
    legal = game.legal_actions()
    if len(legal) == 1:
        return legal[0]
    counts = INCIDENCE[list(game.hands[game.actor])].sum(0)
    def quality(action):
        a, b = TILES[action // 2]
        head = game.heads[action % 2]
        exposed = b if a == head else a
        return 3 * counts[exposed] + (a + b) / 12
    return max(legal, key=quality)


def sampled_game(obs, rng):
    game = Game(0)
    game.hands, game.sleep = sample_hands(obs, rng)
    game.actor, game.phase = 0, "play"
    game.heads = tuple(obs[168:182].reshape(2, 7).argmax(1).tolist())
    game.absent = obs[140:168].reshape(4, 7).astype(bool).tolist()
    played = obs[28:140].reshape(4, 28)
    game.played_by = [int(played[:, tile].argmax()) if played[:, tile].any() else -1 for tile in range(28)]
    game.scores = np.rint(obs[186:188] * 6).astype(int).tolist()
    game.multiplier = 2 ** int(round(float(obs[188]) * 16))
    game.passes = int(round(float(obs[189]) * 4))
    game.results, game.actions, game.history = [], [], []
    game.finished, game.winner = False, None
    # O rollout termina ao resolver a mão; nunca consulta uma distribuição futura.
    game._deal = lambda: None
    return game


def search_choices(obs, samples=24):
    from .bots import baseline_choices
    legal = np.flatnonzero(obs[-60:])
    # Busca fica restrita a finais; abertura e decisões triviais seguem counts.
    if (len(legal) == 1 or legal.max() >= 56 or not obs[168:182].any() or
            obs[:28].sum() > 3 or obs[182:186].sum() * 6 > 12.01):
        return baseline_choices(obs, "counts")
    rng = np.random.default_rng(zlib.crc32(np.asarray(obs, dtype=np.float16).tobytes()))
    values = np.zeros(len(legal), dtype=float)
    for _ in range(samples):
        sampled = sampled_game(obs, rng)
        for index, action in enumerate(legal):
            game = copy.copy(sampled)
            game.hands = [hand.copy() for hand in sampled.hands]
            game.absent = [row.copy() for row in sampled.absent]
            game.played_by = sampled.played_by.copy()
            game.results, game.actions, game.history = [], [], []
            game.scores = sampled.scores.copy()
            game.act(int(action))
            while not game.results:
                game.act(quick_counts(game))
            values[index] += match_value(*game.scores, game.multiplier)
    best = legal[np.isclose(values, values.max(), atol=1e-8, rtol=0)]
    preferred = np.intersect1d(best, baseline_choices(obs, "counts"))
    return preferred if len(preferred) else best
