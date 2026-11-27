"""RecurrentPPO com máscara na distribuição em coleta, predição E treinamento."""
from pathlib import Path
from contextlib import contextmanager
import json
import os
import random
import numpy as np
import torch
from sb3_contrib import MaskablePPO, RecurrentPPO
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy

from .game import N_ACTIONS


class MaskedRecurrentPolicy(RecurrentActorCriticPolicy):
    """A máscara viaja na observação e, portanto, também nos minibatches recorrentes.

    Linhas de padding têm máscara vazia e são ignoradas pelo RecurrentPPO.
    Para elas usamos logits finitos; estados reais sempre têm uma ação legal.
    """
    def _set_mask(self, obs):
        self._action_mask = obs[..., -N_ACTIONS:] > 0.5

    @staticmethod
    def _process_sequence(features, lstm_states, episode_starts, lstm):
        """Reseta na entrada e usa cuDNN em lote se não há resets internos.

        O buffer recorrente separa episódios em sequências. O SB3 original cai
        num loop por timestep mesmo quando o único reset está no primeiro passo.
        Mantemos o caminho original para qualquer reset no meio da sequência.
        """
        n_seq = lstm_states[0].shape[1]
        sequence = features.reshape(n_seq, -1, lstm.input_size).swapaxes(0, 1)
        starts = episode_starts.to(features.dtype).reshape(n_seq, -1).swapaxes(0, 1)
        if sequence.shape[0] == 1 or not torch.any(starts[1:]):
            keep = (1 - starts[0]).view(1, n_seq, 1)
            output, states = lstm(sequence, (lstm_states[0] * keep, lstm_states[1] * keep))
            return output.transpose(0, 1).flatten(0, 1), states
        return RecurrentActorCriticPolicy._process_sequence(
            features, lstm_states, episode_starts.to(features.dtype), lstm)

    def _get_action_dist_from_latent(self, latent_pi):
        logits = self.action_net(latent_pi)
        mask = self._action_mask
        # Evita distribuição degenerada nas linhas artificiais de padding.
        mask = mask | ~mask.any(dim=-1, keepdim=True)
        return self.action_dist.proba_distribution(action_logits=logits.masked_fill(~mask, -1e8))

    def forward(self, obs, lstm_states, episode_starts, deterministic=False):
        self._set_mask(obs)
        return super().forward(obs, lstm_states, episode_starts, deterministic)

    def evaluate_actions(self, obs, actions, lstm_states, episode_starts):
        self._set_mask(obs)
        return super().evaluate_actions(obs, actions, lstm_states, episode_starts)

    def get_distribution(self, obs, lstm_states, episode_starts):
        self._set_mask(obs)
        return super().get_distribution(obs, lstm_states, episode_starts)


def build_model(algorithm, env, *, device="auto", seed=0, n_steps=128,
                batch_size=1024, n_epochs=4, learning_rate=3e-4, hidden_size=128,
                gae_lambda=.95, decision_only=False):
    common = dict(env=env, device=device, seed=seed, n_steps=n_steps,
                  batch_size=batch_size, n_epochs=n_epochs, learning_rate=learning_rate,
                  gamma=1.0, gae_lambda=gae_lambda, ent_coef=0.01, target_kl=0.03, verbose=0)
    if algorithm == "recurrent":
        from .decision_ppo import DecisionRecurrentPPO
        cls = DecisionRecurrentPPO if decision_only else RecurrentPPO
        return cls(MaskedRecurrentPolicy, policy_kwargs={
            "lstm_hidden_size": hidden_size, "n_lstm_layers": 1,
            "net_arch": dict(pi=[128], vf=[128]), "ortho_init": False}, **common)
    return MaskablePPO("MlpPolicy", policy_kwargs={
        "net_arch": dict(pi=[256, 128], vf=[256, 128]), "ortho_init": False}, **common)


def save_model(model, path, algorithm, extra=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.zip")
    model.save(str(temporary))
    os.replace(temporary, path.with_suffix(".zip"))
    metadata = path.with_suffix(".tmp.json")
    metadata.write_text(json.dumps({"algorithm": algorithm,
        "observation_version": 1, "engine_rng_version": 2,
        "decision_only": type(model).__name__ == "DecisionRecurrentPPO",
        **(extra or {})}, indent=2))
    os.replace(metadata, path.with_suffix(".json"))


@contextmanager
def preserve_random_state():
    """Carregar um checkpoint não deve trocar a semente do experimento chamador."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    cpu_state, seed = torch.get_rng_state(), torch.initial_seed()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
        elif torch.cuda.is_initialized():
            torch.cuda.manual_seed_all(seed)


def load_model(path, device="cpu", env=None):
    with preserve_random_state():
        return _load_model(path, device, env)


def _load_model(path, device="cpu", env=None):
    path = Path(path)
    metadata = json.loads(path.with_suffix(".json").read_text())
    if metadata["algorithm"] == "team_recurrent":
        from .team_policy import load_team
        return load_team(path, device)[0], "team_recurrent"
    if metadata["algorithm"] == "team_q":
        from .q_policy import load_q
        return load_q(path, device)[0], "team_q"
    from .decision_ppo import DecisionRecurrentPPO
    cls = (DecisionRecurrentPPO if metadata.get("decision_only") else RecurrentPPO) if metadata["algorithm"] == "recurrent" else MaskablePPO
    return cls.load(str(path), env=env, device=device), metadata["algorithm"]


def warm_start(model, path, algorithm):
    """Transfere ator/crítico; mantém novo otimizador, hiperparâmetros e contadores."""
    source, kind = load_model(path, model.device)
    if kind != algorithm:
        raise ValueError("Algoritmo do warm-start não corresponde ao modelo novo")
    model.policy.load_state_dict(source.policy.state_dict(), strict=True)
