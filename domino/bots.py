"""Jogadores recebem somente a mesma observação disponível ao aprendiz."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from .game import CEDE, KEEP, REDEAL, N_ACTIONS, TILES


def baseline_choices(obs, name, rng=None):
    """Conjunto de melhores ações, incluindo empates, sem consultar estado oculto."""
    legal = np.flatnonzero(obs[-N_ACTIONS:])
    if len(legal) == 1:
        return legal
    if name == "random":
        return legal
    if name == "tactical":
        from .tactics import tactical_choices
        return tactical_choices(obs)
    if name == "search":
        from .search_teacher import search_choices
        return search_choices(obs)
    if name == "pimc" or name.startswith("pimc"):
        from .pimc import pimc_choices
        dets = 12
        if "_" in name:
            try:
                dets = int(name.split("_", 1)[1])
            except ValueError:
                dets = 12
        return pimc_choices(obs, rng if rng is not None else np.random.default_rng(0),
                            determinizations=dets, rollout_policy="counts")
    if name == "search":
        from .search_teacher import search_choices
        return search_choices(obs)
    if REDEAL in legal:
        return np.array([REDEAL])
    hand = np.flatnonzero(obs[:28])
    counts = np.zeros(7, dtype=int)
    for t in hand:
        for n in set(TILES[t]):
            counts[n] += 1
    plays = legal[legal < 56]
    if not len(plays):
        return np.array([KEEP])
    if name == "counts" and CEDE in legal and counts.max() <= 2:
        return np.array([CEDE])
    heads = obs[168:182].reshape(2, 7)
    def quality(action):
        tile, side = divmod(int(action), 2)
        a, b = TILES[tile]
        if name == "high":
            return a + b
        # Mantém números abundantes; só usa a mão própria e as cabeças públicas.
        if heads.any():
            head = int(heads[side].argmax())
            exposed = b if a == head else a
            return 3 * counts[exposed] + (a + b) / 12
        return 3 * (counts[a] + counts[b]) + (a + b) / 12
    values = np.array([quality(a) for a in plays])
    return plays[values == values.max()]


def baseline_action(obs, name, rng):
    choices = baseline_choices(obs, name, rng=rng)
    # Não consome aleatoriedade em turnos obrigatórios, preservando replays.
    if np.count_nonzero(obs[-N_ACTIONS:]) == 1 or (name != "random" and int(choices[0]) >= 56):
        return int(choices[0])
    return int(rng.choice(choices))


class ModelPlayer:
    def __init__(self, checkpoint, device="cpu"):
        from .policies import load_model
        self.model, self.algorithm = load_model(checkpoint, device=device)
        self.states = {}
        self.fast_cpu = str(self.model.device) == "cpu"

    def reset(self):
        self.states.clear()

    def actor_logits(self, obs, seat):
        """Actor congelado em CPU, evitando overhead de predict/oneDNN em batch=1.

        Equações e pesos da LSTM são os mesmos do PyTorch, inclusive ordem i,f,g,o.
        A memória permanece separada por jogador. Não executa o crítico.
        """
        import torch
        import torch.nn.functional as F
        if self.algorithm in ("team_recurrent", "team_q"):
            return self.model.single_logits(obs, self.states, seat)
        policy = self.model.policy
        with torch.no_grad():
            features = policy.pi_features_extractor(torch.as_tensor(obs).unsqueeze(0))
            if self.algorithm == "recurrent":
                lstm = policy.lstm_actor
                if lstm.num_layers != 1:
                    raise ValueError("Actor CPU otimizado requer LSTM de uma camada")
                if seat not in self.states:
                    zeros = torch.zeros(1, lstm.hidden_size)
                    self.states[seat] = (zeros, zeros.clone())
                h, c = self.states[seat]
                gates = F.linear(features, lstm.weight_ih_l0, lstm.bias_ih_l0)
                gates = gates + F.linear(h, lstm.weight_hh_l0, lstm.bias_hh_l0)
                i, f, g, o = gates.chunk(4, dim=-1)
                c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
                h = torch.sigmoid(o) * torch.tanh(c)
                self.states[seat] = (h, c)
                features = h
            latent = policy.mlp_extractor.forward_actor(features)
            logits = policy.action_net(latent).squeeze(0)
            mask = torch.as_tensor(obs[-N_ACTIONS:] > .5)
            return logits.masked_fill(~mask, -1e8)

    def act(self, obs, seat, deterministic=False):
        if self.fast_cpu:
            import torch
            logits = self.actor_logits(obs, seat)
            return int(logits.argmax()) if deterministic else int(torch.multinomial(logits.softmax(-1), 1).item())
        if self.algorithm in ("recurrent", "team_recurrent", "team_q"):
            state = self.states.get(seat)
            action, state = self.model.predict(obs, state=state,
                episode_start=np.array([state is None]), deterministic=deterministic)
            self.states[seat] = state
        else:
            action, _ = self.model.predict(obs, action_masks=obs[-N_ACTIONS:].astype(bool),
                                            deterministic=deterministic)
        return int(action)


def read_pool(directory):
    manifest = Path(directory) / "pool.json"
    if not manifest.exists():
        return []
    return json.loads(manifest.read_text())["checkpoints"]
