"""PPO recorrente: crítico em todos os turnos, ator somente nas escolhas reais."""
import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.utils import explained_variance

from .game import N_ACTIONS


def actor_objective(logp, old_logp, entropy, advantages, choices, clip_range=.2):
    """Padding/turnos obrigatórios não alteram a escala da atualização do ator."""
    if not choices.any():
        zero = logp.sum() * 0
        return zero, zero, zero.detach(), zero.detach()
    advantage = advantages[choices]
    advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
    delta = logp[choices] - old_logp[choices]
    ratio = delta.exp()
    policy = -torch.minimum(advantage * ratio, advantage * ratio.clamp(1 - clip_range, 1 + clip_range)).mean()
    entropy_loss = -entropy[choices].mean()
    kl = ((ratio - 1) - delta).mean().detach()
    clipped = ((ratio - 1).abs() > clip_range).float().mean().detach()
    return policy, entropy_loss, kl, clipped


class DecisionRecurrentPPO(RecurrentPPO):
    def train(self):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        vf_clip = self.clip_range_vf(self._current_progress_remaining) if self.clip_range_vf else None
        metrics = []
        stop = False
        for _ in range(self.n_epochs):
            for data in self.rollout_buffer.get(self.batch_size):
                valid = data.mask > 1e-8
                choices = valid & (data.observations[:, -N_ACTIONS:].sum(-1) > 1)
                values, logp, entropy = self.policy.evaluate_actions(
                    data.observations, data.actions.long().flatten(), data.lstm_states, data.episode_starts)
                values = values.flatten()
                policy, ent, kl, clipped = actor_objective(logp, data.old_log_prob, entropy,
                                                          data.advantages, choices, clip_range)
                if vf_clip is not None:
                    values = data.old_values + (values - data.old_values).clamp(-vf_clip, vf_clip)
                value = ((values - data.returns) ** 2)[valid].mean()
                if self.target_kl is not None and kl > 1.5 * self.target_kl:
                    stop = True
                    break
                loss = policy + self.ent_coef * ent + self.vf_coef * value
                self.policy.optimizer.zero_grad()
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
                metrics.append([policy.item(), ent.item(), value.item(), kl.item(), clipped.item(),
                                loss.item(), grad.item(), choices.sum().item() / max(1, valid.sum().item())])
            self._n_updates += 1
            if stop:
                break
        if metrics:
            names = ["policy_gradient_loss", "entropy_loss", "value_loss", "approx_kl", "clip_fraction",
                     "loss", "grad_norm", "choice_fraction"]
            for name, value in zip(names, np.mean(metrics, axis=0)):
                self.logger.record("train/" + name, value)
        self.logger.record("train/explained_variance", explained_variance(
            self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten()))
        self.logger.record("train/n_updates", self._n_updates)
        self.logger.record("train/clip_range", clip_range)
