"""Rede Q estado-ação Dueling recorrente (Deep Monte Carlo / TD-lambda, estilo DouZero).

Estima Q(s, a) diretamente para cada ação legal usando exclusivamente informação
pública (`obs`, `summary`, `candidates`) com memória LSTM reiniciada por mão.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .game import N_ACTIONS
from .tactics import ACTION_FEATURES, SUMMARY_FEATURES, public_features
from .team_policy import COMPACT_OBS_SIZE, _ortho_init, extract_compact_obs


class TeamQNetwork(nn.Module):
    """Dueling State-Action Q-Network recorrente com cabeça auxiliar de crença."""

    def __init__(self, hidden_size: int = 128, action_emb_dim: int = 16):
        super().__init__()
        self.hidden_size = hidden_size
        self.action_emb_dim = action_emb_dim
        in_dim = COMPACT_OBS_SIZE + SUMMARY_FEATURES
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.Tanh(),
        )
        self.lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.value_head = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.LayerNorm(128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.action_emb = nn.Embedding(N_ACTIONS, action_emb_dim)
        self.advantage_head = nn.Sequential(
            nn.Linear(hidden_size + ACTION_FEATURES + action_emb_dim, 128),
            nn.LayerNorm(128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.belief = nn.Linear(hidden_size, 21)

        self.apply(lambda m: _ortho_init(m, math.sqrt(2.0)))
        _ortho_init(self.value_head[-1], 0.5)
        _ortho_init(self.advantage_head[-1], 0.05)

    def forward(
        self,
        observations: torch.Tensor,
        summaries: torch.Tensor,
        candidates: torch.Tensor,
        states=None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Retorna `(q_values[..., 60], belief_logits[..., 3, 7], next_states)`.

        Ações ilegais recebem `-1e8` para argmax/amostragem segura.
        """
        compact = extract_compact_obs(observations)
        encoded = self.encoder(torch.cat((compact, summaries), dim=-1))
        hidden, states = self.lstm(encoded, states)

        value = self.value_head(hidden)  # (..., 1)
        lead_shape = hidden.shape[:-1]
        ctx = hidden.unsqueeze(-2).expand(*lead_shape, N_ACTIONS, self.hidden_size)
        act_ids = torch.arange(N_ACTIONS, device=observations.device)
        act_e = self.action_emb(act_ids).view(*((1,) * len(lead_shape)), N_ACTIONS, self.action_emb_dim)
        act_e = act_e.expand(*lead_shape, N_ACTIONS, self.action_emb_dim)

        adv_in = torch.cat((ctx, candidates, act_e), dim=-1)
        raw_adv = self.advantage_head(adv_in).squeeze(-1)  # (..., 60)

        mask = observations[..., -N_ACTIONS:] > 0.5
        safe_mask = mask | ~mask.any(dim=-1, keepdim=True)
        mask_f = safe_mask.to(raw_adv.dtype)
        # Dueling: subtrai média da vantagem somente sobre ações legais.
        adv_mean = (raw_adv * mask_f).sum(dim=-1, keepdim=True) / mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        q_raw = value + (raw_adv - adv_mean)
        q_masked = q_raw.masked_fill(~safe_mask, -1e8)
        belief_logits = self.belief(hidden).reshape(*lead_shape, 3, 7)
        return q_masked, belief_logits, states


class TeamQAgent:
    """Wrapper de inferência compatível com `team_evaluate`, `evaluate` e `ModelPlayer`."""

    def __init__(self, policy: TeamQNetwork, device: str = "cpu", temperature: float = 0.05):
        self.device = torch.device(device)
        self.policy = policy.to(self.device).eval()
        self.temperature = float(temperature)
        self.reset_per_hand = True

    @torch.no_grad()
    def predict(self, observation, state=None, episode_start=None, deterministic: bool = True, **kwargs):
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
        q_values, _, states = self.policy(*inputs, states)
        q = q_values[:, 0]
        if deterministic:
            actions = q.argmax(dim=-1)
        else:
            temp = max(self.temperature, 1e-3)
            legal = torch.as_tensor(obs[:, -N_ACTIONS:] > 0.5, device=self.device)
            logits = (q / temp).masked_fill(~legal, -1e8)
            actions = torch.distributions.Categorical(logits=logits).sample()
        result = actions.cpu().numpy()
        return (result[0] if single else result), tuple(x.cpu().numpy() for x in states)

    @torch.no_grad()
    def single_logits(self, obs: np.ndarray, states: dict, seat: int) -> torch.Tensor:
        summary, candidates = public_features(obs)
        inputs = [torch.as_tensor(x, device=self.device)[None, None] for x in (obs, summary, candidates)]
        q_values, _, updated = self.policy(*inputs, states.get(seat))
        states[seat] = updated
        q = q_values[0, 0]
        temp = max(self.temperature, 1e-3)
        legal = torch.as_tensor(obs[-N_ACTIONS:] > 0.5, device=self.device)
        return (q / temp).masked_fill(~legal, -1e8).cpu()


def save_q(
    policy: TeamQNetwork,
    path,
    *,
    config: dict,
    optimizer=None,
    target_policy: TeamQNetwork | None = None,
    matches: int = 0,
    timesteps: int = 0,
    equity_state: dict | None = None,
    extra: dict | None = None,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.pt")
    torch.save({
        "policy": policy.state_dict(),
        "target_policy": target_policy.state_dict() if target_policy is not None else None,
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "matches": matches,
        "timesteps": timesteps,
        "config": config,
        "equity_state": equity_state,
        "torch_rng": torch.get_rng_state(),
    }, temporary)
    os.replace(temporary, path.with_suffix(".pt"))
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps({
        "algorithm": "team_q",
        "observation_version": 1,
        "engine_rng_version": 2,
        "feature_version": 2,
        "reset_per_hand": True,
        "matches": matches,
        "timesteps": timesteps,
        "config": config,
        **(extra or {}),
    }, indent=2))
    os.replace(temporary, path.with_suffix(".json"))


def load_q(path, device: str = "cpu") -> tuple[TeamQAgent, dict]:
    checkpoint = torch.load(Path(path).with_suffix(".pt"), map_location=device, weights_only=False)
    cfg = checkpoint.get("config", {})
    policy = TeamQNetwork(
        hidden_size=cfg.get("hidden_size", 128),
        action_emb_dim=cfg.get("action_emb_dim", 16),
    )
    policy.load_state_dict(checkpoint["policy"])
    agent = TeamQAgent(policy, device=device, temperature=cfg.get("eval_temperature", 0.05))
    return agent, checkpoint
