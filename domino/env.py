"""Uma partida até 6 por episódio; um aprendiz e três políticas congeladas."""
from __future__ import annotations

from collections import Counter
import gymnasium as gym
import numpy as np

from .bots import ModelPlayer, baseline_action, read_pool
from .game import Game, N_ACTIONS
from .observation import OBS_SIZE, observe
from .rewards import team_hand_potential


class DominoEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, opponent="counts", partner="counts", learner_seat=None,
                 selfplay_dir=None, selfplay_fraction=0.5, record=False,
                 reward_mode="terminal", potential_scale=0.5,
                 lead_weight=.06, balance_weight=.02,
                 match_seed_start=None, match_seed_stride=1):
        super().__init__()
        self.action_space = gym.spaces.Discrete(N_ACTIONS)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_SIZE,), np.float32)
        self.opponent = opponent
        self.partner = partner
        self.fixed_seat = learner_seat
        self.selfplay_dir = selfplay_dir
        self.selfplay_fraction = selfplay_fraction
        self.record = record
        self.episodes = 0
        self.match_seed_start = match_seed_start
        self.match_seed_stride = match_seed_stride
        self.pool = []
        self.models = {}
        if reward_mode not in ("terminal", "potential", "team_potential"):
            raise ValueError("reward_mode deve ser terminal, potential ou team_potential")
        if potential_scale < 0:
            raise ValueError("potential_scale precisa ser não negativo")
        self.reward_mode = reward_mode
        self.potential_scale = potential_scale
        if lead_weight < 0 or balance_weight < 0:
            raise ValueError("Pesos cooperativos precisam ser não negativos")
        self.lead_weight = lead_weight
        self.balance_weight = balance_weight

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None or not hasattr(self, "deal_rng"):
            self.deal_rng = np.random.default_rng(int(self.np_random.integers(2**63)))
        self.episodes += 1
        self.seat = int(self.np_random.integers(4)) if self.fixed_seat is None else self.fixed_seat
        self.game_seed = (self.match_seed_start + (self.episodes - 1) * self.match_seed_stride
                          if self.match_seed_start is not None else int(self.deal_rng.integers(2**31)))
        self.game = Game(self.game_seed)
        self.start_round = self.game.round_number
        self.decisions = 0
        self.trace = []
        self.seat_models = {}
        for s in range(4):
            if s == self.seat:
                continue
            name = self.partner if s % 2 == self.seat % 2 else self.opponent
            if name not in ("random", "high", "counts", "tactical", "search") and not name.startswith("pimc"):
                if name not in self.models:
                    self.models[name] = ModelPlayer(name)
                self.seat_models[s] = self.models[name]
        if self.selfplay_dir and (self.episodes == 1 or self.episodes % 25 == 0):
            self.pool = read_pool(self.selfplay_dir)
        if self.pool and self.np_random.random() < self.selfplay_fraction:
            # Uma versão congelada por partida; pesos privados, memória por assento.
            checkpoint = str(self.np_random.choice(self.pool))
            if checkpoint not in self.models:
                self.models[checkpoint] = ModelPlayer(checkpoint)
            self.models[checkpoint].reset()
            self.seat_models = {s: self.models[checkpoint] for s in range(4) if s != self.seat}
        for model in self.models.values():
            model.reset()
        active = {id(m) for m in self.seat_models.values()}
        # Conserva o pool atual: reabrir ZIP/otimizador a cada partida custa mais
        # que a simulação. Retira versões aposentadas que não estão em uso.
        keep = set(self.pool) | {self.opponent, self.partner}
        self.models = {k: m for k, m in self.models.items() if id(m) in active or k in keep}
        self._advance()
        if self.game.finished:
            # Sem ação do aprendiz: começa outro episódio, em vez de retornar estado terminal no reset.
            return self.reset()
        return observe(self.game, self.seat), {"seat": self.seat}

    def _act(self, action, obs=None):
        if self.record:
            self.trace.append({"seat": self.game.actor, "action": int(action),
                               "observation": (observe(self.game, self.game.actor)
                                               if obs is None else obs).tolist()})
        self.game.act(action)

    def _advance(self):
        while not self.game.finished and self.game.actor != self.seat:
            actor = self.game.actor
            obs = observe(self.game, actor)
            if actor in self.seat_models:
                action = self.seat_models[actor].act(obs, actor)
            else:
                name = self.partner if actor % 2 == self.seat % 2 else self.opponent
                action = baseline_action(obs, name, self.np_random)
            self._act(action, obs)

    def action_masks(self):
        mask = np.zeros(N_ACTIONS, dtype=bool)
        if not self.game.finished:
            mask[self.game.legal_actions()] = True
        return mask

    def score_potential(self):
        # Phi(terminal)=0 é essencial: a soma telescopa sem premiar placar final.
        if self.game.finished:
            return 0.0
        team = self.seat % 2
        return self.potential_scale * (self.game.scores[team] - self.game.scores[1 - team]) / self.game.target

    def hand_potential(self):
        if self.game.finished or self.reward_mode != "team_potential":
            return 0.0
        return team_hand_potential([len(h) for h in self.game.hands], self.seat,
                                   self.lead_weight, self.balance_weight)

    def reward_potential(self):
        return self.score_potential() + self.hand_potential()

    def step(self, action):
        if self.game.finished:
            raise RuntimeError("Episódio encerrado: chame reset()")
        use_potential = self.reward_mode != "terminal"
        previous_score = self.score_potential() if use_potential else 0.0
        previous_hand = self.hand_potential() if use_potential else 0.0
        self.decisions += 1
        self._act(int(action))
        self._advance()
        done = self.game.finished
        info = {"round": self.game.round_number}
        if done:
            win = self.game.winner == self.seat % 2
            reward = 1.0 if win else -1.0
            info["match"] = {"win": win, "seat": self.seat, "scores": self.game.scores,
                "hands": self.game.round_number, "decisions": self.decisions,
                "all_actions": len(self.game.actions), "seed": self.game_seed,
                "kinds": dict(Counter(r["kind"] for r in self.game.results))}
            if self.record:
                info["replay"] = {"seed": self.game_seed, "engine_rng_version": self.game.rng_version,
                                  "actions": self.game.actions,
                                  "results": self.game.results, "trace": self.trace}
            obs = np.zeros(OBS_SIZE, dtype=np.float32)
        else:
            reward = 0.0
            obs = observe(self.game, self.seat)
        if use_potential:
            # Para gamma=1: soma(r') = resultado - Phi(inicial), constante
            # em relação às ações. Não há bônus líquido por carro ou cruzada.
            score_delta = self.score_potential() - previous_score
            hand_delta = self.hand_potential() - previous_hand
            shaping = score_delta + hand_delta
            info["reward_components"] = {"terminal": reward, "potential_delta": shaping,
                                         "score_delta": score_delta, "hand_delta": hand_delta}
            reward += shaping
        return obs, reward, done, False, info
