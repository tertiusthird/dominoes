"""Busca PIMC (Perfect Information Monte Carlo) 100% livre de vazamento.

Reconstrói determinizações válidas das mãos ocultas e do dorme usando
EXCLUSIVAMENTE a observação pública `obs` (mão própria, pedras jogadas,
contagens, ausências deduzidas de passes e dorme anunciado), simula o restante
da mão atual para cada ação legal e escolhe a ação com maior ganho médio de
equidade de partida (ΔW).
"""
from __future__ import annotations

import copy
import zlib
import numpy as np
import torch

from .bots import baseline_action
from .game import CEDE, Event, Game, KEEP, N_ACTIONS, PASS, REDEAL, TILES
from .match_equity import EQUITY_TABLE_6, hand_equity_reward, score_snapshot
from .observation import observe
from .search_teacher import quick_counts, sample_hands
from .tactics import INCIDENCE_BOOL, TILE_A, TILE_B, privileged_state, public_features


def sample_determinization(obs: np.ndarray, rng: np.random.Generator, max_retries: int = 24) -> Game:
    """Amostra um `Game` válido no ponto atual da mão usando só `obs`.

    O observador ocupa o assento 0; rel 1, 2, 3 ocupam os assentos 1, 2, 3.
    """
    own_hand = set(int(t) for t in np.flatnonzero(obs[:28] > 0.5))
    played_matrix = obs[28:140].reshape(4, 28) > 0.5
    played_by = [-1] * 28
    played_set = set()
    for rel in range(4):
        for t in np.flatnonzero(played_matrix[rel]):
            played_by[int(t)] = rel
            played_set.add(int(t))

    absent_arr = obs[140:168].reshape(4, 7) > 0.5
    heads_raw = obs[168:182].reshape(2, 7)
    heads = (int(heads_raw[0].argmax()), int(heads_raw[1].argmax())) if heads_raw.any() else None
    counts = [int(round(float(obs[182 + i]) * 6.0)) for i in range(4)]
    score_own = int(round(float(obs[186]) * 6.0))
    score_opp = int(round(float(obs[187]) * 6.0))
    multiplier = 2 ** int(round(float(obs[188]) * 16.0))
    passes = int(round(float(obs[189]) * 4.0))
    cessions = int(round(float(obs[190]) * 2.0))
    phase_idx = int(obs[191:195].argmax())
    phase = ("five", "forced", "open", "play")[phase_idx]
    opening_own = float(obs[199]) > 0.5
    public_sleep = set(int(t) for t in np.flatnonzero(obs[200:228] > 0.5))
    forced_arr = np.flatnonzero(obs[228:256] > 0.5)
    forced_tile = int(forced_arr[0]) if len(forced_arr) else -1

    # Pedras ainda não localizadas (para distribuir entre rel 1, 2, 3 e dorme restante).
    unknown = [t for t in range(28) if t not in own_hand and t not in played_set and t not in public_sleep]
    sleep_cap = max(0, 4 - len(public_sleep))
    target_caps = [counts[1], counts[2], counts[3], sleep_cap]

    # Matriz de permissão por pedra desconhecida x 4 compartimentos (rel 1, 2, 3, dorme).
    allowed_slots = {}
    for t in unknown:
        a, b = int(TILE_A[t]), int(TILE_B[t])
        slots = []
        for s in range(3):
            if not (absent_arr[s + 1, a] or absent_arr[s + 1, b]):
                slots.append(s)
        slots.append(3)  # dorme sempre permitido
        allowed_slots[t] = slots

    assigned = None
    for _ in range(max_retries):
        caps = target_caps.copy()
        buckets = [set(), set(), set(), set(public_sleep)]
        # MRV (Minimum Remaining Values) com desempate aleatório para alta taxa de sucesso.
        order = list(unknown)
        rng.shuffle(order)
        order.sort(key=lambda t: len(allowed_slots[t]))
        ok = True
        for t in order:
            choices = [s for s in allowed_slots[t] if caps[s] > 0]
            if not choices:
                ok = False
                break
            weights = np.array([caps[s] for s in choices], dtype=np.float64)
            weights /= weights.sum()
            chosen = int(rng.choice(choices, p=weights))
            buckets[chosen].add(t)
            caps[chosen] -= 1
        if ok:
            assigned = buckets
            break

    if assigned is None:
        # Fallback seguro caso restrições sintéticas impeçam encaixe exato.
        order = list(unknown)
        rng.shuffle(order)
        assigned = [set(), set(), set(), set(public_sleep)]
        cursor = 0
        for s, cap in enumerate(target_caps):
            assigned[s].update(order[cursor:cursor + cap])
            cursor += cap

    # Monta o objeto Game no exato estado da mão atual (observador = assento 0).
    game = Game.__new__(Game)
    seed_int = int(rng.integers(2**31))
    import random
    game.seed = seed_int
    game.rng_version = 2
    game.rng = random.Random(seed_int)
    game.opening_rng = random.Random(seed_int ^ 0x51A7)
    game.target = 6
    game.scores = [score_own, score_opp]
    game.multiplier = multiplier
    if phase == "forced":
        game.opening_team = None
    elif opening_own:
        game.opening_team = 0
    else:
        game.opening_team = 1 if (score_own > 0 or score_opp > 0) else None
    game.finished = False
    game.winner = None
    game.round_number = 1
    game.results = []
    game.actions = []
    game.hands = [set(own_hand), assigned[0], assigned[1], assigned[2]]
    game.sleep = assigned[3]
    game.heads = heads
    game.played_by = played_by
    game.absent = [[bool(absent_arr[s, n]) for n in range(7)] for s in range(4)]
    game.public_sleep = set(public_sleep)
    game.history = []
    game.passes = passes
    game.cessions = cessions
    game.forced_tile = forced_tile
    game.actor = 0
    game.phase = phase
    return game


def _rollout_hand(game: Game, rng: np.random.Generator, rollout_policy: str = "tactical", model_player=None) -> float:
    """Simula apenas o restante da mão atual e retorna o ganho de equidade ΔW."""
    before = score_snapshot(game)
    start_results = len(game.results)
    if model_player is not None:
        model_player.reset()
    while not game.finished and len(game.results) == start_results:
        obs = observe(game, game.actor)
        if model_player is not None:
            action = model_player.act(obs, game.actor, deterministic=True)
        else:
            action = baseline_action(obs, rollout_policy, rng)
        game.act(action)
    after = score_snapshot(game)
    return hand_equity_reward(before, after, team=0)


def _clone_game(src: Game, seed_offset: int) -> Game:
    import random
    g = Game.__new__(Game)
    g.seed = src.seed + seed_offset
    g.rng_version = getattr(src, "rng_version", 2)
    g.rng = random.Random(g.seed)
    g.opening_rng = random.Random(g.seed ^ 0x51A7)
    g.target = src.target
    g.scores = src.scores.copy()
    g.multiplier = src.multiplier
    g.opening_team = src.opening_team
    g.finished = src.finished
    g.winner = src.winner
    g.round_number = src.round_number
    g.results = src.results.copy()
    g.actions = []
    g.hands = [h.copy() for h in src.hands]
    g.sleep = src.sleep.copy()
    g.heads = src.heads
    g.played_by = src.played_by.copy()
    g.absent = [row.copy() for row in src.absent]
    g.public_sleep = src.public_sleep.copy()
    g.history = src.history.copy()
    g.passes = src.passes
    g.cessions = src.cessions
    g.forced_tile = src.forced_tile
    g.actor = src.actor
    g.phase = src.phase
    return g


def pimc_action_values(
    obs: np.ndarray,
    rng: np.random.Generator,
    *,
    determinizations: int = 16,
    rollout_policy: str = "counts",
    model_player=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Estima o ganho médio de equidade ΔW para cada ação legal via PIMC."""
    legal = np.flatnonzero(obs[-N_ACTIONS:] > 0.5)
    if len(legal) <= 1:
        return legal, np.zeros(len(legal), dtype=np.float64)

    totals = np.zeros(len(legal), dtype=np.float64)
    for d_idx in range(determinizations):
        base_game = sample_determinization(obs, rng)
        before = score_snapshot(base_game)
        start_results = len(base_game.results)
        for idx, action in enumerate(legal):
            sim = _clone_game(base_game, d_idx * 64 + idx + 1)
            sim.act(int(action))
            if sim.finished or len(sim.results) > start_results:
                val = hand_equity_reward(before, score_snapshot(sim), team=0)
            else:
                if model_player is not None:
                    model_player.reset()
                while not sim.finished and len(sim.results) == start_results:
                    o = observe(sim, sim.actor)
                    if model_player is not None:
                        a = model_player.act(o, sim.actor, deterministic=True)
                    else:
                        a = baseline_action(o, rollout_policy, rng)
                    sim.act(a)
                val = hand_equity_reward(before, score_snapshot(sim), team=0)
            totals[idx] += val
    return legal, totals / max(1, determinizations)


def pimc_choices(
    obs: np.ndarray,
    rng: np.random.Generator,
    *,
    determinizations: int = 16,
    rollout_policy: str = "counts",
    model_player=None,
) -> np.ndarray:
    """Retorna as melhores ações segundo busca PIMC (exclusivamente pública)."""
    legal, values = pimc_action_values(
        obs, rng, determinizations=determinizations,
        rollout_policy=rollout_policy, model_player=model_player,
    )
    if len(legal) <= 1:
        return legal
    best = values.max()
    return legal[np.isclose(values, best, atol=1e-7, rtol=0.0)]


def _build_det_game_from_obs(obs: np.ndarray, rng: np.random.Generator) -> Game:
    """Constrói um Game determinizado usando emparelhamento bipartido exato (`sample_hands`)."""
    hands, sleep = sample_hands(obs, rng)
    game = Game.__new__(Game)
    import random
    seed_int = int(rng.integers(2**31))
    game.seed = seed_int
    game.rng_version = 2
    game.rng = random.Random(seed_int)
    game.opening_rng = random.Random(seed_int ^ 0x51A7)
    game.target = 6
    game.scores = np.rint(obs[186:188] * 6.0).astype(int).tolist()
    game.multiplier = 1 << int(round(float(obs[188]) * 16.0))
    phase_idx = int(obs[191:195].argmax())
    game.phase = ("five", "forced", "open", "play")[phase_idx]
    opening_own = float(obs[199]) > 0.5
    if game.phase == "forced":
        game.opening_team = None
    elif opening_own:
        game.opening_team = 0
    else:
        game.opening_team = 1 if (game.scores[0] > 0 or game.scores[1] > 0) else None
    game.finished = False
    game.winner = None
    game.round_number = 1
    game.results = []
    game.actions = []
    game.hands = hands
    game.sleep = sleep
    heads_raw = obs[168:182].reshape(2, 7)
    game.heads = (int(heads_raw[0].argmax()), int(heads_raw[1].argmax())) if heads_raw.any() else None
    played = obs[28:140].reshape(4, 28)
    game.played_by = [int(played[:, t].argmax()) if played[:, t].any() else -1 for t in range(28)]
    game.absent = (obs[140:168].reshape(4, 7) > 0.5).tolist()
    game.public_sleep = set(int(t) for t in np.flatnonzero(obs[200:228] > 0.5))
    game.history = []
    game.passes = int(round(float(obs[189]) * 4.0))
    game.cessions = int(round(float(obs[190]) * 2.0))
    forced_arr = np.flatnonzero(obs[228:256] > 0.5)
    game.forced_tile = int(forced_arr[0]) if len(forced_arr) else -1
    game.actor = 0
    # Rollout termina ao resolver a mão atual; nunca embaralha mão futura.
    game._deal = lambda: None
    return game


class NeuralPIMCPlayer:
    """Busca PIMC nos finais (e opcionalmente crítico 1-ply) guiada por rede neural treinada.

    100% livre de vazamento: recebe EXCLUSIVAMENTE `obs` público.
    Mantém o estado LSTM da política neural base ao longo da mão (resetando a cada nova mão)
    e aciona busca PIMC em lote na GPU nas decisões incertas de final de mão.
    """

    def __init__(
        self,
        agent,
        *,
        equity_table: np.ndarray | None = None,
        samples: int = 24,
        mode: str = "neural_endgame",
        max_hand_tiles: int = 4,
        max_total_tiles: int = 14,
        skip_confident: float = 0.95,
        prior_weight: float = 0.04,
    ):
        if mode not in ("neural_endgame", "counts_endgame", "critic_1ply"):
            raise ValueError("mode deve ser neural_endgame, counts_endgame ou critic_1ply")
        self.agent = agent
        self.device = agent.device
        self.equity_table = EQUITY_TABLE_6 if equity_table is None else np.asarray(equity_table, dtype=np.float64)
        self.samples = int(samples)
        self.mode = mode
        self.max_hand_tiles = int(max_hand_tiles)
        self.max_total_tiles = int(max_total_tiles)
        self.skip_confident = float(skip_confident)
        self.prior_weight = float(prior_weight)
        self.reset_per_hand = True
        self.states: dict[int, tuple] = {}
        self.rounds: dict[int, int] = {}
        self.search_calls = 0
        self.search_overrides = 0
        self.total_choices = 0

    def reset(self):
        self.states.clear()
        self.rounds.clear()

    @torch.no_grad()
    def _base_logits(self, obs: np.ndarray, seat: int, rnd: int) -> torch.Tensor:
        if self.rounds.get(seat) != rnd:
            self.states.pop(seat, None)
            self.rounds[seat] = rnd
        return self.agent.single_logits(obs, self.states, seat)

    @torch.no_grad()
    def _eval_neural_rollout(self, sim_games: list[Game], before_snap: tuple) -> np.ndarray:
        """Simula todas as determinizações em lote na GPU usando a própria rede neural."""
        n = len(sim_games)
        policy = self.agent.policy
        # Estados LSTM por (simulação, assento) iniciando no ponto do final.
        h = torch.zeros(1, n * 4, policy.hidden_size, device=self.device)
        c = torch.zeros_like(h)
        while True:
            pending = []
            for idx, g in enumerate(sim_games):
                if not g.finished and not g.results:
                    legal = g.legal_actions()
                    if len(legal) == 1:
                        g.act(legal[0])
                        continue
                    s = g.actor
                    o = observe(g, s)
                    sm, cd = public_features(o)
                    pending.append((idx, s, o, sm, cd))
            if not pending:
                # Verifica se algum jogo ainda tem ações forçadas pendentes.
                still_open = False
                for g in sim_games:
                    while not g.finished and not g.results:
                        legal = g.legal_actions()
                        if len(legal) == 1:
                            g.act(legal[0])
                        else:
                            still_open = True
                            break
                if not still_open:
                    break
                continue
            slot_ids = torch.as_tensor([4 * idx + s for idx, s, *_ in pending], device=self.device)
            obs_t = torch.as_tensor(np.stack([r[2] for r in pending]), device=self.device)[:, None]
            sum_t = torch.as_tensor(np.stack([r[3] for r in pending]), device=self.device)[:, None]
            cand_t = torch.as_tensor(np.stack([r[4] for r in pending]), device=self.device)[:, None]
            if hasattr(policy, "forward_actor"):
                logits, _, (nh, nc) = policy.forward_actor(obs_t, sum_t, cand_t, (h[:, slot_ids], c[:, slot_ids]))
            else:
                logits, _, (nh, nc) = policy(obs_t, sum_t, cand_t, (h[:, slot_ids], c[:, slot_ids]))
            h[:, slot_ids], c[:, slot_ids] = nh, nc
            acts = logits[:, 0].argmax(dim=-1).cpu().numpy()
            for (idx, *_), a in zip(pending, acts):
                sim_games[idx].act(int(a))

        vals = np.empty(n, dtype=np.float64)
        for idx, g in enumerate(sim_games):
            vals[idx] = hand_equity_reward(before_snap, score_snapshot(g), team=0, table=self.equity_table)
        return vals

    @torch.no_grad()
    def _eval_critic_1ply(self, sim_games: list[Game], before_snap: tuple) -> np.ndarray:
        """Avalia 1 passo adiante usando o crítico centralizado da rede em 1 único batch GPU."""
        policy = self.agent.policy
        vals = np.zeros(len(sim_games), dtype=np.float64)
        pending = []
        for idx, g in enumerate(sim_games):
            if g.finished or g.results:
                vals[idx] = hand_equity_reward(before_snap, score_snapshot(g), team=0, table=self.equity_table)
            else:
                # Perspectiva do assento 0 (observador original).
                o = observe(g, 0)
                sm, _ = public_features(o)
                priv = privileged_state(g, 0)
                pending.append((idx, o, sm, priv))
        if pending:
            obs_t = torch.as_tensor(np.stack([r[1] for r in pending]), device=self.device)
            sum_t = torch.as_tensor(np.stack([r[2] for r in pending]), device=self.device)
            priv_t = torch.as_tensor(np.stack([r[3] for r in pending]), device=self.device)
            preds = policy.values(obs_t, sum_t, priv_t).cpu().numpy()
            for (idx, *_), v in zip(pending, preds):
                vals[idx] = float(v)
        return vals

    @torch.no_grad()
    def act_with_policy(
        self,
        obs: np.ndarray,
        seat: int,
        rnd: int = 1,
        *,
        search_temp: float = 0.015,
    ) -> tuple[int, np.ndarray, bool]:
        """Retorna `(acao, distribuicao_alvo_60, usou_busca)` mantendo zero vazamento."""
        legal = np.flatnonzero(obs[-N_ACTIONS:] > 0.5)
        logits = self._base_logits(obs, seat, rnd)
        if len(legal) <= 1:
            action = int(legal[0])
            probs = np.zeros(N_ACTIONS, dtype=np.float32)
            probs[action] = 1.0
            return action, probs, False
        self.total_choices += 1
        probs_t = logits.softmax(-1)
        top_p = float(probs_t.max().item())
        base_action = int(logits.argmax().item())

        # Não gasta busca se a rede já tem altíssima confiança ou fora da fase "play".
        hand_cnt = int(round(float(obs[:28].sum())))
        total_cnt = int(round(float(obs[182:186].sum() * 6.0)))
        in_play = obs[168:182].any() and legal.max() < 56
        if not in_play or top_p >= self.skip_confident:
            return base_action, probs_t.numpy().astype(np.float32), False
        if self.mode != "critic_1ply" and (hand_cnt > self.max_hand_tiles or total_cnt > self.max_total_tiles):
            return base_action, probs_t.numpy().astype(np.float32), False

        self.search_calls += 1
        rng = np.random.default_rng(zlib.crc32(np.asarray(obs, dtype=np.float16).tobytes()))
        n_leg = len(legal)
        sim_games: list[Game] = []
        before_snap = None
        for d_idx in range(self.samples):
            try:
                base_g = _build_det_game_from_obs(obs, rng)
            except ValueError:
                base_g = sample_determinization(obs, rng)
                base_g._deal = lambda: None
            if before_snap is None:
                before_snap = score_snapshot(base_g)
            for a_idx, a in enumerate(legal):
                sim = _clone_game(base_g, d_idx * 64 + a_idx + 1)
                sim._deal = lambda: None
                sim.act(int(a))
                sim_games.append(sim)

        if self.mode == "counts_endgame":
            vals = np.empty(len(sim_games), dtype=np.float64)
            for idx, g in enumerate(sim_games):
                while not g.finished and not g.results:
                    g.act(quick_counts(g))
                vals[idx] = hand_equity_reward(before_snap, score_snapshot(g), team=0, table=self.equity_table)
        elif self.mode == "critic_1ply":
            vals = self._eval_critic_1ply(sim_games, before_snap)
        else:
            vals = self._eval_neural_rollout(sim_games, before_snap)

        mean_vals = vals.reshape(self.samples, n_leg).mean(axis=0)
        log_probs = logits.log_softmax(-1).numpy()
        scores = mean_vals + self.prior_weight * log_probs[legal]
        best_action = int(legal[int(np.argmax(scores))])
        if best_action != base_action:
            self.search_overrides += 1
        scaled = (scores - scores.max()) / max(1e-6, float(search_temp))
        exp_s = np.exp(np.clip(scaled, -60.0, 0.0))
        target_probs = np.zeros(N_ACTIONS, dtype=np.float32)
        target_probs[legal] = (exp_s / exp_s.sum()).astype(np.float32)
        return best_action, target_probs, True

    @torch.no_grad()
    def act(self, obs: np.ndarray, seat: int, rnd: int = 1) -> int:
        action, _, _ = self.act_with_policy(obs, seat, rnd)
        return action

