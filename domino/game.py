"""Motor independente de RL. Assentos 0,1,2,3 em sentido anti-horário."""
from __future__ import annotations

import random
from dataclasses import dataclass

TILES = tuple((a, b) for a in range(7) for b in range(a, 7))
TILE_ID = {tile: i for i, tile in enumerate(TILES)}
DOUBLES = tuple(TILE_ID[(n, n)] for n in range(7))
PASS, KEEP, REDEAL, CEDE = 56, 57, 58, 59
N_ACTIONS = 60


def tile_id(a: int, b: int) -> int:
    return TILE_ID[tuple(sorted((a, b)))]


def finish_kind(tile: int, heads: tuple[int, int]) -> tuple[str, int]:
    a, b = TILES[tile]
    both = heads[0] in (a, b) and heads[1] in (a, b)
    if a == b:
        return ("cruzada", 4) if both else ("carro", 2)
    return ("la_e_lo", 3) if both and heads[0] != heads[1] else ("normal", 1)


@dataclass(frozen=True)
class Event:
    player: int
    kind: str
    tile: int = -1
    side: int = -1


class Game:
    def __init__(self, seed: int | None = None, target: int = 6, rng_version: int = 2):
        self.seed = seed
        self.rng = random.Random(seed)
        # A iniciativa de abertura não pode alterar as próximas distribuições.
        self.opening_rng = random.Random(None if seed is None else seed ^ 0x51A7)
        if rng_version not in (1, 2):
            raise ValueError("Versão de RNG desconhecida")
        self.rng_version = rng_version
        self.target = target
        self.scores = [0, 0]
        self.multiplier = 1
        self.opening_team: int | None = None  # None: consulta pelo maior carro
        self.finished = False
        self.winner: int | None = None
        self.round_number = 0
        self.results: list[dict] = []
        self.actions: list[int] = []
        self._deal()

    def _deal(self):
        self.round_number += 1
        deck = list(range(28))
        self.rng.shuffle(deck)
        self.hands = [set(deck[s * 6:(s + 1) * 6]) for s in range(4)]
        self.sleep = set(deck[24:])
        self.heads: tuple[int, int] | None = None
        self.played_by = [-1] * 28
        self.absent = [[False] * 7 for _ in range(4)]
        self.public_sleep = set()
        self.history: list[Event] = []
        self.passes = 0
        self.cessions = 0
        self.forced_tile = -1
        counts = [len(hand.intersection(DOUBLES)) for hand in self.hands]
        if 6 in counts:
            self.actor = counts.index(6)
            self._award(self.actor % 2, 1, "six_doubles", self.actor)
        elif 5 in counts:
            self.actor = counts.index(5)
            self.phase = "five"
        else:
            self._select_opener()

    def _select_opener(self):
        if self.opening_team is None:
            for tile in reversed(DOUBLES):
                holder = next((s for s, hand in enumerate(self.hands) if tile in hand), None)
                if holder is not None:
                    self.actor = holder
                    self.forced_tile = tile
                    self.phase = "forced"
                    self.history.append(Event(holder, "announce", tile))
                    return
                self.public_sleep.add(tile)
            raise AssertionError("Quatro pedras no dorme não podem conter sete carros")
        initiative_rng = self.rng if self.rng_version == 1 else self.opening_rng
        self.actor = self.opening_team + 2 * initiative_rng.randrange(2)
        self.phase = "open"

    def legal_actions(self) -> list[int]:
        if self.finished:
            return []
        if self.phase == "five":
            return [KEEP, REDEAL]
        if self.phase == "forced":
            return [2 * self.forced_tile]
        hand = sorted(self.hands[self.actor])
        if self.phase == "open":
            return [2 * t for t in hand] + ([CEDE] if self.cessions < 2 else [])
        actions = []
        left, right = self.heads
        for tile in hand:
            ends = TILES[tile]
            if left in ends:
                actions.append(2 * tile)
            if right != left and right in ends:
                actions.append(2 * tile + 1)
        return actions or [PASS]

    def act(self, action: int):
        action = int(action)
        if action not in self.legal_actions():
            raise ValueError(f"Ação ilegal {action}, fase={self.phase}, jogador={self.actor}")
        self.actions.append(action)
        if action == REDEAL:
            self._deal()  # preserva direito de saída e multiplicador
            return
        if action == KEEP:
            self._select_opener()
            return
        if action == CEDE:
            self.history.append(Event(self.actor, "cede"))
            self.cessions += 1
            self.actor = (self.actor + 2) % 4
            return
        if action == PASS:
            for n in self.heads:
                self.absent[self.actor][n] = True
            self.history.append(Event(self.actor, "pass"))
            self.passes += 1
            if self.passes == 4:
                self._close()
            else:
                self.actor = (self.actor + 1) % 4
            return
        tile, side = divmod(action, 2)
        old_heads = self.heads
        self.hands[self.actor].remove(tile)
        self.played_by[tile] = self.actor
        self.history.append(Event(self.actor, "play", tile, side))
        a, b = TILES[tile]
        if old_heads is None:
            self.heads = (a, b)
        else:
            head = old_heads[side]
            exposed = b if a == head else a
            self.heads = (exposed, old_heads[1]) if side == 0 else (old_heads[0], exposed)
        if not self.hands[self.actor]:
            kind, points = finish_kind(tile, old_heads)
            self._award(self.actor % 2, points, kind, self.actor)
            return
        self.passes = 0
        self.phase = "play"
        self.actor = (self.actor + 1) % 4

    def _close(self):
        sums = [sum(sum(TILES[t]) for t in hand) for hand in self.hands]
        low = min(sums)
        teams = {s % 2 for s, value in enumerate(sums) if value == low}
        if len(teams) == 1:
            self._award(teams.pop(), 1, "closed", None, sums)
        else:
            self.results.append({"round": self.round_number, "kind": "tie", "points": 0,
                                 "multiplier": self.multiplier, "pips": sums,
                                 "revealed_hands": [sorted(h) for h in self.hands]})
            self.multiplier *= 2
            self.opening_team = None
            self._deal()

    def _award(self, team, base, kind, player, sums=None):
        points = base * self.multiplier
        self.scores[team] += points
        result = {"round": self.round_number, "kind": kind, "team": team, "player": player,
                  "base": base, "multiplier": self.multiplier, "points": points,
                  "scores": self.scores.copy()}
        if sums is not None:
            result.update(pips=sums, revealed_hands=[sorted(h) for h in self.hands])
        self.results.append(result)
        self.opening_team = team
        self.multiplier = 1
        if self.scores[team] >= self.target:
            self.finished = True
            self.winner = team
        else:
            self._deal()

    def check_invariants(self):
        groups = [self.sleep, *self.hands, {t for t, owner in enumerate(self.played_by) if owner >= 0}]
        assert sum(map(len, groups)) == 28
        assert set().union(*groups) == set(range(28))
        assert len(self.sleep) == 4
        assert not self.finished or self.scores[self.winner] >= self.target
        if not self.finished:
            assert self.legal_actions()
