"""Controle positivo: a política mascarada consegue aprender uma tarefa simples?"""
import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from .game import N_ACTIONS, TILES
from .observation import OBS_SIZE
from .policies import build_model
from .vector import ObservationMaskVec


class HighestTileBandit(gym.Env):
    """Quatro pedras válidas. Acertar a de maior soma dá +1, as outras -1.

    Não é dominó: serve só para verificar otimização, reset e máscara usando
    exatamente as dimensões de observação/ação e as classes de política do jogo.
    """
    def __init__(self):
        self.action_space = gym.spaces.Discrete(N_ACTIONS)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_SIZE,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        tiles = self.np_random.choice(28, size=4, replace=False)
        self.obs = np.zeros(OBS_SIZE, dtype=np.float32)
        self.obs[tiles] = 1
        self.obs[-N_ACTIONS:][2 * tiles] = 1
        self.highest = max(sum(TILES[t]) for t in tiles)
        return self.obs.copy(), {}

    def action_masks(self):
        return self.obs[-N_ACTIONS:].astype(bool)

    def step(self, action):
        action = int(action)
        if not self.action_masks()[action]:
            raise ValueError("Ação ilegal no controle positivo")
        reward = 1. if sum(TILES[action // 2]) == self.highest else -1.
        return self.obs.copy(), reward, True, False, {}


def accuracy(model, algorithm, env, episodes=1024):
    env.seed(7_000_000)
    obs = env.reset()
    wins = 0
    for _ in range(episodes // env.num_envs):
        if algorithm == "recurrent":
            actions, _ = model.predict(obs, episode_start=np.ones(env.num_envs, bool), deterministic=True)
        else:
            actions, _ = model.predict(obs, action_masks=obs[:, -N_ACTIONS:].astype(bool), deterministic=True)
        obs, rewards, _, _ = env.step(actions)
        wins += int((rewards > 0).sum())
    return wins / episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--output", default="runs/diagnostics/positive_control.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = []
    for algorithm in ("ppo", "recurrent"):
        env = ObservationMaskVec(DummyVecEnv([HighestTileBandit for _ in range(8)]))
        model = build_model(algorithm, env, device="cpu", n_steps=16, batch_size=128,
                            n_epochs=4, learning_rate=1e-3, hidden_size=32, seed=42)
        before = accuracy(model, algorithm, env)
        model.learn(total_timesteps=args.steps)
        after = accuracy(model, algorithm, env)
        results.append({"algorithm": algorithm, "initial_accuracy": before, "final_accuracy": after,
                        "timesteps": model.num_timesteps, "passed": after > .85 and after > before + .3})
        env.close()
        print(json.dumps(results[-1]), flush=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2))
    if not all(result["passed"] for result in results):
        raise SystemExit("Controle positivo falhou: investigar otimização antes de interpretar dominó")


if __name__ == "__main__":
    main()
