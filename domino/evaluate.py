"""Avaliação balanceada por ambiente/assento, com sementes independentes do treino."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
import torch

from .bots import baseline_action
from .game import N_ACTIONS
from .vector import make_vector


def wilson(wins, n):
    z = 1.95996398454
    p = wins / n
    denominator = 1 + z * z / n
    middle = (p + z * z / (2 * n)) / denominator
    radius = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [float(middle - radius), float(middle + radius)]


def evaluate(model=None, algorithm="ppo", *, matches=256, n_envs=16, seed=1_000_000,
             opponent="counts", partner="counts", baseline="random", deterministic=True,
             replay_dir=None):
    if matches < 1:
        raise ValueError("matches precisa ser positivo")
    n_envs = min(n_envs, matches)
    env = make_vector(n_envs, backend="dummy", seed=seed, fixed_seats=True,
                      opponent=opponent, partner=partner, record=replay_dir is not None,
                      scheduled_seeds=True)
    rng = np.random.default_rng(seed)
    targets = np.array([(matches + i) // n_envs for i in range(n_envs)])
    counts = np.zeros(n_envs, dtype=int)
    starts = np.ones(n_envs, dtype=bool)
    last_rounds = np.full(n_envs, -1, dtype=int)
    reset_per_hand = bool(getattr(model, "reset_per_hand", False)) if model is not None else False
    states = None
    outcomes = []
    kinds = Counter()
    start = time.perf_counter()
    if replay_dir:
        Path(replay_dir).mkdir(parents=True, exist_ok=True)
    try:
        obs = env.reset()
        while (counts < targets).any():
            if model is None:
                actions = [baseline_action(o, baseline, rng) for o in obs]
            elif algorithm in ("recurrent", "team_recurrent", "team_q"):
                actions, states = model.predict(obs, state=states, episode_start=starts,
                                                deterministic=deterministic)
            else:
                actions, _ = model.predict(obs, action_masks=obs[:, -N_ACTIONS:].astype(bool),
                                            deterministic=deterministic)
            obs, rewards, dones, infos = env.step(actions)
            starts = dones.copy()
            for i, (done, info) in enumerate(zip(dones, infos)):
                rnd = info.get("round")
                if reset_per_hand and not done and rnd is not None and last_rounds[i] != -1 and rnd != last_rounds[i]:
                    starts[i] = True
                last_rounds[i] = -1 if done else (rnd if rnd is not None else last_rounds[i])
                if done and counts[i] < targets[i]:
                    counts[i] += 1
                    outcomes.append(info["match"])
                    kinds.update(info["match"]["kinds"])
                    if replay_dir:
                        Path(replay_dir, f"match_{len(outcomes):06d}.json").write_text(
                            json.dumps(info["replay"]))
    finally:
        env.close()
    wins = sum(m["win"] for m in outcomes)
    return {"matches": len(outcomes), "wins": wins, "win_rate": wins / len(outcomes),
            "win_rate_ci95": wilson(wins, len(outcomes)), "seed": seed,
            "opponent": opponent, "partner": partner, "deterministic": deterministic,
            "seed_schedule_version": 2,
            "outcomes": [{k: m[k] for k in ("seed", "seat", "win")} for m in outcomes],
            "mean_hands": float(np.mean([m["hands"] for m in outcomes])),
            "mean_decisions": float(np.mean([m["decisions"] for m in outcomes])),
            "mean_all_actions": float(np.mean([m["all_actions"] for m in outcomes])),
            "by_seat": {str(s): {"matches": sum(m["seat"] == s for m in outcomes),
                         "wins": sum(m["win"] for m in outcomes if m["seat"] == s)} for s in range(4)},
            "kinds": dict(kinds), "seconds": time.perf_counter() - start}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    parser.add_argument("--baseline", choices=["random", "high", "counts", "tactical", "search"], default="random")
    parser.add_argument("--opponent", default="counts")
    parser.add_argument("--partner", default="counts", help="baseline ou caminho para checkpoint")
    parser.add_argument("--matches", type=int, default=1000)
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2_000_000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True,
                        help="--no-deterministic amostra a política, como na coleta do PPO")
    parser.add_argument("--output", default="runs/evaluation.json")
    parser.add_argument("--replay-dir")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model, algorithm = None, "ppo"
    if args.checkpoint:
        from .policies import load_model
        model, algorithm = load_model(args.checkpoint, args.device)
    result = evaluate(model, algorithm, matches=args.matches, n_envs=args.n_envs,
                      seed=args.seed, opponent=args.opponent, partner=args.partner,
                      baseline=args.baseline, replay_dir=args.replay_dir,
                      deterministic=args.deterministic)
    result["checkpoint"] = args.checkpoint
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "outcomes"}, indent=2))


if __name__ == "__main__":
    main()
