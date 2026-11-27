"""Ator recorrente privado, crítico opcionalmente centralizado e checkpoint próprio.

Suporta dois modos de entrada (`input_mode`):
- `"full"`: compatível bit a bit com `transfer_recurrent_actor` a partir de checkpoints SB3.
- `"compact"`: preserva o estado público acumulado + resumo tático + todos os eventos
  ocorridos **desde a última decisão do próprio jogador** (até 6 eventos), passados por
  um encoder MLP com LayerNorm antes da LSTM.
"""
from __future__ import annotations

from pathlib import Path
import json
import math
import os

import numpy as np
import torch
from torch import nn

from .game import N_ACTIONS
from .observation import HISTORY_LENGTH, HISTORY_WIDTH, OBS_SIZE
from .tactics import ACTION_FEATURES, SUMMARY_FEATURES, public_features

RECENT_EVENTS = 6
STATIC_OBS_SIZE = 256  # obs[:256]: mão, jogadas, ausências, cabeças, contagens, placar, contexto, dorme, carro
COMPACT_OBS_SIZE = STATIC_OBS_SIZE + RECENT_EVENTS * HISTORY_WIDTH + N_ACTIONS


def extract_compact_obs(observations: torch.Tensor) -> torch.Tensor:
    """Extrai estado público + eventos desde a última decisão do jogador + máscara.

    Funciona em qualquer shape `(..., OBS_SIZE)` sem loops Python.
    Em `observation.py`, `obs[..., 256:712]` contém os últimos 12 eventos (38 dims cada),
    onde o canal 0 de cada evento indica `event.player == seat` (assento relativo 0).
    Mantemos os últimos `RECENT_EVENTS` slots e mascaramos eventos anteriores à última
    ação do próprio jogador, preservando integralmente toda a sequência ocorrida entre
    duas decisões consecutivas do aprendiz.
    """
    static = observations[..., :STATIC_OBS_SIZE]
    mask = observations[..., -N_ACTIONS:]
    history = observations[..., STATIC_OBS_SIZE:STATIC_OBS_SIZE + HISTORY_LENGTH * HISTORY_WIDTH]
    history = history.reshape(*observations.shape[:-1], HISTORY_LENGTH, HISTORY_WIDTH)
    recent = history[..., -RECENT_EVENTS:, :]  # (..., RECENT_EVENTS, 38)
    # Canal 0 == 1 indica ação do próprio jogador (rel 0).
    # Encontramos o último evento do próprio jogador na janela recente e mantemos
    # apenas os eventos estritamente posteriores a ele.
    is_self = recent[..., 0] > 0.5  # (..., RECENT_EVENTS)
    idx = torch.arange(RECENT_EVENTS, device=observations.device)
    self_pos = torch.where(is_self, idx, torch.full_like(idx, -1))
    last_self = self_pos.max(dim=-1, keepdim=True).values  # (..., 1)
    keep = (idx > last_self).unsqueeze(-1).to(recent.dtype)
    filtered = (recent * keep).reshape(*observations.shape[:-1], RECENT_EVENTS * HISTORY_WIDTH)
    return torch.cat((static, filtered, mask), dim=-1)


def _ortho_init(module: nn.Module, gain: float = math.sqrt(2.0)):
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class TeamPolicy(nn.Module):
    def __init__(self, hidden_size: int = 128, input_mode: str = "full"):
        super().__init__()
        if input_mode not in ("full", "compact"):
            raise ValueError("input_mode deve ser 'full' ou 'compact'")
        self.hidden_size = hidden_size
        self.input_mode = input_mode
        if input_mode == "compact":
            in_dim = COMPACT_OBS_SIZE + SUMMARY_FEATURES
            self.encoder = nn.Sequential(
                nn.Linear(in_dim, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.Tanh(),
            )
            self.lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True)
            critic_in = COMPACT_OBS_SIZE + SUMMARY_FEATURES + 140
            crit_h1 = max(256, hidden_size * 2)
            crit_h2 = max(128, hidden_size)
            actor_h = max(128, hidden_size)
            cand_h = max(64, hidden_size // 2)
            self.critic = nn.Sequential(
                nn.Linear(critic_in, crit_h1), nn.LayerNorm(crit_h1), nn.Tanh(),
                nn.Linear(crit_h1, crit_h2), nn.LayerNorm(crit_h2), nn.Tanh(),
                nn.Linear(crit_h2, 1),
            )
            self.actor = nn.Sequential(
                nn.Linear(hidden_size, actor_h), nn.LayerNorm(actor_h), nn.Tanh(),
                nn.Linear(actor_h, N_ACTIONS),
            )
            self.candidate = nn.Sequential(
                nn.Linear(hidden_size + ACTION_FEATURES, cand_h), nn.LayerNorm(cand_h), nn.Tanh(),
                nn.Linear(cand_h, 1),
            )
            self.belief = nn.Linear(hidden_size, 21)
            self.apply(lambda m: _ortho_init(m, math.sqrt(2.0)))
            _ortho_init(self.actor[-1], 0.01)
            _ortho_init(self.candidate[-1], 0.01)
            _ortho_init(self.critic[-1], 1.0)
        else:
            self.encoder = None
            self.lstm = nn.LSTM(OBS_SIZE + SUMMARY_FEATURES, hidden_size, batch_first=True)
            self.actor = nn.Sequential(nn.Linear(hidden_size, 128), nn.Tanh(), nn.Linear(128, N_ACTIONS))
            self.candidate = nn.Sequential(nn.Linear(hidden_size + ACTION_FEATURES, 64), nn.Tanh(), nn.Linear(64, 1))
            self.belief = nn.Linear(hidden_size, 21)
            self.critic = nn.Sequential(
                nn.Linear(OBS_SIZE + SUMMARY_FEATURES + 140, 256), nn.Tanh(),
                nn.Linear(256, 128), nn.Tanh(), nn.Linear(128, 1),
            )

    def _actor_input(self, observations: torch.Tensor, summaries: torch.Tensor) -> torch.Tensor:
        if self.input_mode == "compact":
            base = extract_compact_obs(observations)
            return self.encoder(torch.cat((base, summaries), dim=-1))
        return torch.cat((observations, summaries), dim=-1)

    def forward_actor(self, observations, summaries, candidates, states=None):
        encoded = self._actor_input(observations, summaries)
        hidden, states = self.lstm(encoded, states)
        contexts = hidden.unsqueeze(-2).expand(*hidden.shape[:-1], N_ACTIONS, self.hidden_size)
        logits = self.actor(hidden) + self.candidate(torch.cat((contexts, candidates), -1)).squeeze(-1)
        mask = observations[..., -N_ACTIONS:] > 0.5
        mask = mask | ~mask.any(-1, keepdim=True)
        logits = logits.masked_fill(~mask, -1e8)
        return logits, self.belief(hidden).reshape(*hidden.shape[:-1], 3, 7), states

    def values(self, observations, summaries, private):
        base = extract_compact_obs(observations) if self.input_mode == "compact" else observations
        return self.critic(torch.cat((base, summaries, private), -1)).squeeze(-1)


class TeamAgent:
    def __init__(self, policy: TeamPolicy, device: str = "cpu", reset_per_hand: bool = False):
        self.device = torch.device(device)
        self.policy = policy.to(self.device).eval()
        self.reset_per_hand = bool(reset_per_hand)

    @torch.no_grad()
    def predict(self, observation, state=None, episode_start=None, deterministic=True, **kwargs):
        obs = np.asarray(observation, dtype=np.float32)
        single = obs.ndim == 1
        if single:
            obs = obs[None]
        public = [public_features(o) for o in obs]
        summaries, candidates = [np.stack(x) for x in zip(*public)]
        states = None
        if state is not None:
            states = tuple(torch.as_tensor(x, device=self.device).clone() for x in state)
            if episode_start is not None:
                keep = torch.as_tensor(~np.asarray(episode_start, dtype=bool), device=self.device)[None, :, None]
                states = tuple(x * keep for x in states)
        inputs = [torch.as_tensor(x, device=self.device).unsqueeze(1) for x in (obs, summaries, candidates)]
        logits, _, states = self.policy.forward_actor(*inputs, states)
        distribution = torch.distributions.Categorical(logits=logits[:, 0])
        actions = logits[:, 0].argmax(-1) if deterministic else distribution.sample()
        result = actions.cpu().numpy()
        return (result[0] if single else result), tuple(x.cpu().numpy() for x in states)

    @torch.no_grad()
    def single_logits(self, obs, states, seat):
        summary, candidates = public_features(obs)
        inputs = [torch.as_tensor(x, device=self.device)[None, None] for x in (obs, summary, candidates)]
        logits, _, updated = self.policy.forward_actor(*inputs, states.get(seat))
        states[seat] = updated
        return logits[0, 0].cpu()


def save_team(policy: TeamPolicy, path, *, config, optimizer=None, matches=0, timesteps=0,
              equity_state=None, extra=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.pt")
    torch.save({
        "policy": policy.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer else None,
        "matches": matches,
        "timesteps": timesteps,
        "config": config,
        "equity_state": equity_state,
        "torch_rng": torch.get_rng_state(),
    }, temporary)
    os.replace(temporary, path.with_suffix(".pt"))
    temporary = path.with_suffix(".tmp.json")
    reset_per_hand = bool(config.get("reset_per_hand", config.get("hand_episodes", False)))
    temporary.write_text(json.dumps({
        "algorithm": "team_recurrent",
        "observation_version": 1,
        "engine_rng_version": 2,
        "feature_version": 2,
        "input_mode": policy.input_mode,
        "reset_per_hand": reset_per_hand,
        "matches": matches,
        "timesteps": timesteps,
        "config": config,
        **(extra or {}),
    }, indent=2))
    os.replace(temporary, path.with_suffix(".json"))


def load_team(path, device="cpu"):
    checkpoint = torch.load(Path(path).with_suffix(".pt"), map_location=device, weights_only=False)
    cfg = checkpoint.get("config", {})
    input_mode = cfg.get("input_mode", "full")
    reset_per_hand = bool(cfg.get("reset_per_hand", cfg.get("hand_episodes", False)))
    policy = TeamPolicy(cfg.get("hidden_size", 128), input_mode=input_mode)
    policy.load_state_dict(checkpoint["policy"])
    return TeamAgent(policy, device, reset_per_hand=reset_per_hand), checkpoint


def transfer_recurrent_actor(policy: TeamPolicy, path, device="cpu"):
    """Preserva exatamente o ator SB3; novos descritores começam com peso zero."""
    if policy.input_mode != "full":
        raise ValueError("transfer_recurrent_actor requer input_mode='full'")
    from .policies import load_model
    source, algorithm = load_model(path, device)
    if algorithm != "recurrent" or source.policy.lstm_actor.hidden_size != policy.hidden_size:
        raise ValueError("Transferência requer ator SB3 recorrente com o mesmo tamanho oculto")
    with torch.no_grad():
        target = policy.lstm.state_dict()
        for name, weight in source.policy.lstm_actor.state_dict().items():
            if name == "weight_ih_l0":
                target[name].zero_()
                target[name][:, :OBS_SIZE].copy_(weight)
            else:
                target[name].copy_(weight)
        policy.lstm.load_state_dict(target)
        policy.actor[0].load_state_dict(source.policy.mlp_extractor.policy_net[0].state_dict())
        policy.actor[2].load_state_dict(source.policy.action_net.state_dict())
        policy.candidate[-1].weight.zero_()
        policy.candidate[-1].bias.zero_()
