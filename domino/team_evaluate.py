"""Avaliação da dupla inteira com suporte a testes pareados (Duplicate Dominoes)
e adversários neurais (checkpoints congelados como régua fixa de progresso).

No modo pareado, cada distribuição (`Game(seed)`) é jogada duas vezes com os
lados invertidos:
  - Jogo A: candidata nos assentos 0/2 vs adversário nos assentos 1/3
  - Jogo B: adversário nos assentos 0/2 vs candidata nos assentos 1/3
Cada par duplicado é tratado como uma unidade estatística no cálculo do IC 95%.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from .bots import baseline_action
from .evaluate import wilson
from .game import Game, N_ACTIONS
from .observation import observe

BASELINE_NAMES = {"counts", "tactical", "search", "high", "random"}


def _is_baseline(name: str) -> bool:
    return name in BASELINE_NAMES or name.startswith("pimc")


def _is_reset_per_hand(model, algorithm: str) -> bool:
    if model is None:
        return False
    return bool(getattr(model, "reset_per_hand", False))


def _predict_batch(model, algorithm, observations, pending, states, rounds, rngs, baseline, deterministic):
    if model is None:
        return [baseline_action(row[2], baseline, rngs[row[0]]) for row in pending]
    if algorithm in ("recurrent", "team_recurrent", "team_q"):
        reset_per_hand = _is_reset_per_hand(model, algorithm)
        if algorithm in ("team_recurrent", "team_q"):
            width = model.policy.hidden_size
        else:
            width = model.policy.lstm_actor.hidden_size
        keys = [(row[0], row[1]) for row in pending]
        starts = []
        previous = []
        for i, seat, _, rnd in pending:
            key = (i, seat)
            prev_state = states.get(key)
            prev_rnd = rounds.get(key)
            should_reset = (prev_state is None) or (reset_per_hand and prev_rnd != rnd)
            starts.append(should_reset)
            if should_reset:
                previous.append((np.zeros((1, 1, width), np.float32), np.zeros((1, 1, width), np.float32)))
            else:
                previous.append(prev_state)
            rounds[key] = rnd
        starts_arr = np.asarray(starts, dtype=bool)
        combined = tuple(np.concatenate([p[j] for p in previous], axis=1) for j in range(2))
        actions, updated = model.predict(
            observations, state=combined, episode_start=starts_arr, deterministic=deterministic
        )
        for k_idx, key in enumerate(keys):
            states[key] = tuple(s[:, k_idx:k_idx + 1].copy() for s in updated)
        return actions
    actions, _ = model.predict(
        observations,
        action_masks=observations[:, -N_ACTIONS:].astype(bool),
        deterministic=deterministic,
    )
    return actions


def evaluate_duo(
    model=None,
    *,
    algorithm: str = "team_recurrent",
    baseline: str = "counts",
    opponent: str = "counts",
    opponent_model=None,
    opponent_algorithm: str = "team_recurrent",
    matches: int = 1024,
    seed: int = 8_000_000,
    n_envs: int = 32,
    deterministic: bool = True,
    teams_override: list[int] | None = None,
    seeds_override: list[int] | None = None,
):
    if opponent_model is None and isinstance(opponent, str) and not _is_baseline(opponent):
        from .policies import load_model
        dev = str(model.device) if (model is not None and hasattr(model, "device")) else "cpu"
        opponent_model, opponent_algorithm = load_model(opponent, dev)

    outcomes = []
    started = time.perf_counter()
    total = len(seeds_override) if seeds_override is not None else matches
    for offset in range(0, total, n_envs):
        size = min(n_envs, total - offset)
        batch_seeds = (
            seeds_override[offset:offset + size]
            if seeds_override is not None
            else [seed + offset + i for i in range(size)]
        )
        games = [Game(s) for s in batch_seeds]
        teams = (
            teams_override[offset:offset + size]
            if teams_override is not None
            else [(offset + i) % 2 for i in range(size)]
        )
        rngs = [np.random.default_rng(s + 10**9 + teams[i] * 10**7) for i, s in enumerate(batch_seeds)]
        states, rounds = {}, {}
        opp_states, opp_rounds = {}, {}
        while True:
            pending_self = []
            pending_opp = []
            for i, game in enumerate(games):
                if opponent_model is None:
                    while not game.finished and game.actor % 2 != teams[i]:
                        obs = observe(game, game.actor)
                        game.act(baseline_action(obs, opponent, rngs[i]))
                    if not game.finished:
                        pending_self.append((i, game.actor, observe(game, game.actor), game.round_number))
                else:
                    if not game.finished:
                        row = (i, game.actor, observe(game, game.actor), game.round_number)
                        if game.actor % 2 == teams[i]:
                            pending_self.append(row)
                        else:
                            pending_opp.append(row)
            if not pending_self and not pending_opp:
                break
            if pending_self:
                obs_s = np.stack([row[2] for row in pending_self])
                acts_s = _predict_batch(
                    model, algorithm, obs_s, pending_self, states, rounds, rngs, baseline, deterministic
                )
                for (i, _, _, _), act in zip(pending_self, acts_s):
                    games[i].act(int(act))
            if pending_opp:
                obs_o = np.stack([row[2] for row in pending_opp])
                acts_o = _predict_batch(
                    opponent_model, opponent_algorithm, obs_o, pending_opp, opp_states, opp_rounds,
                    rngs, opponent, deterministic
                )
                for (i, _, _, _), act in zip(pending_opp, acts_o):
                    games[i].act(int(act))
        for i, game in enumerate(games):
            outcomes.append({
                "seed": batch_seeds[i],
                "team": teams[i],
                "win": game.winner == teams[i],
                "hands": game.round_number,
            })
    wins = sum(o["win"] for o in outcomes)
    return {
        "matches": total,
        "wins": wins,
        "win_rate": wins / max(1, total),
        "win_rate_ci95": wilson(wins, max(1, total)),
        "seed": seed,
        "seed_schedule_version": 3,
        "opponent": opponent,
        "baseline": baseline if model is None else None,
        "deterministic": deterministic,
        "mean_hands": float(np.mean([o["hands"] for o in outcomes])) if outcomes else 0.0,
        "seconds": time.perf_counter() - started,
        "outcomes": outcomes,
    }


def evaluate_paired(
    model=None,
    *,
    algorithm: str = "team_recurrent",
    baseline: str = "counts",
    opponent: str = "counts",
    opponent_model=None,
    opponent_algorithm: str = "team_recurrent",
    pairs: int = 512,
    seed: int = 8_000_000,
    n_envs: int = 32,
    deterministic: bool = True,
    include_outcomes: bool = False,
):
    """Avaliação pareada (Duplicate Dominoes): cada seed jogada nos dois lados.

    `pairs` distribuições geram `2 * pairs` partidas totais.
    """
    started = time.perf_counter()
    if opponent_model is None and isinstance(opponent, str) and not _is_baseline(opponent):
        from .policies import load_model
        dev = str(model.device) if (model is not None and hasattr(model, "device")) else "cpu"
        opponent_model, opponent_algorithm = load_model(opponent, dev)

    seeds_a = [seed + i for i in range(pairs)]
    res_a = evaluate_duo(
        model, algorithm=algorithm, baseline=baseline, opponent=opponent,
        opponent_model=opponent_model, opponent_algorithm=opponent_algorithm,
        n_envs=n_envs, deterministic=deterministic,
        seeds_override=seeds_a, teams_override=[0] * pairs,
    )
    res_b = evaluate_duo(
        model, algorithm=algorithm, baseline=baseline, opponent=opponent,
        opponent_model=opponent_model, opponent_algorithm=opponent_algorithm,
        n_envs=n_envs, deterministic=deterministic,
        seeds_override=seeds_a, teams_override=[1] * pairs,
    )
    both_win = 0
    both_lose = 0
    split_win_a = 0
    split_win_b = 0
    diffs = np.empty(pairs, dtype=np.float64)
    for i, (oa, ob) in enumerate(zip(res_a["outcomes"], res_b["outcomes"])):
        wa, wb = bool(oa["win"]), bool(ob["win"])
        diffs[i] = 0.5 * (int(wa) + int(wb)) - 0.5
        if wa and wb:
            both_win += 1
        elif not wa and not wb:
            both_lose += 1
        elif wa:
            split_win_a += 1
        else:
            split_win_b += 1

    total_matches = 2 * pairs
    total_wins = res_a["wins"] + res_b["wins"]
    win_rate = total_wins / max(1, total_matches)
    mean_diff = float(diffs.mean()) if pairs else 0.0
    se = float(diffs.std(ddof=1) / math.sqrt(pairs)) if pairs > 1 else 0.0
    paired_ci95 = [
        float(max(0.0, 0.5 + mean_diff - 1.95996398454 * se)),
        float(min(1.0, 0.5 + mean_diff + 1.95996398454 * se)),
    ]
    decisive = both_win + both_lose
    if decisive > 0:
        z_stat = abs(both_win - both_lose) / math.sqrt(decisive)
        p_value = float(math.erfc(z_stat / math.sqrt(2.0)))
    else:
        p_value = 1.0

    result = {
        "paired": True,
        "pairs": pairs,
        "matches": total_matches,
        "wins": total_wins,
        "win_rate": win_rate,
        "win_rate_ci95": paired_ci95,
        "wilson_ci95": wilson(total_wins, max(1, total_matches)),
        "both_win": both_win,
        "both_lose": both_lose,
        "splits": split_win_a + split_win_b,
        "paired_net_advantage": (both_win - both_lose) / max(1, pairs),
        "p_value": p_value,
        "seed": seed,
        "opponent": opponent,
        "baseline": baseline if model is None else None,
        "deterministic": deterministic,
        "mean_hands": 0.5 * (res_a["mean_hands"] + res_b["mean_hands"]),
        "seconds": time.perf_counter() - started,
    }
    if include_outcomes:
        result["outcomes"] = res_a["outcomes"] + res_b["outcomes"]
    return result


def evaluate_team(
    model,
    *,
    algorithm: str = "team_recurrent",
    matches: int = 1024,
    seed: int = 8_000_000,
    n_envs: int = 32,
    opponents: tuple[str, ...] = ("counts", "tactical"),
    benchmark: tuple[str, object, str] | None = None,
    paired: bool = True,
    include_outcomes: bool = False,
):
    results = {}
    for opponent in opponents:
        if paired:
            r = evaluate_paired(
                model, algorithm=algorithm, opponent=opponent,
                pairs=max(1, matches // 2), seed=seed, n_envs=n_envs,
                include_outcomes=include_outcomes,
            )
            results[opponent] = r
        else:
            r = evaluate_duo(
                model, algorithm=algorithm, opponent=opponent,
                matches=matches, seed=seed, n_envs=n_envs,
            )
            results[opponent] = r if include_outcomes else {k: v for k, v in r.items() if k != "outcomes"}
    if benchmark is not None:
        b_label, b_model, b_alg = benchmark
        if paired:
            results[b_label] = evaluate_paired(
                model, algorithm=algorithm, opponent=b_label,
                opponent_model=b_model, opponent_algorithm=b_alg,
                pairs=max(1, matches // 2), seed=seed, n_envs=n_envs,
                include_outcomes=include_outcomes,
            )
        else:
            r = evaluate_duo(
                model, algorithm=algorithm, opponent=b_label,
                opponent_model=b_model, opponent_algorithm=b_alg,
                matches=matches, seed=seed, n_envs=n_envs,
            )
            results[b_label] = r if include_outcomes else {k: v for k, v in r.items() if k != "outcomes"}
    return {
        "matches_per_opponent": matches,
        "paired": paired,
        "seed": seed,
        "opponents": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint")
    parser.add_argument("--baseline", default="counts", choices=["counts", "tactical", "search", "pimc", "high", "random"])
    parser.add_argument("--opponent", default="counts", help="baseline ou caminho para checkpoint")
    parser.add_argument("--matches", type=int, default=2048)
    parser.add_argument("--paired", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=9_000_000)
    parser.add_argument("--n-envs", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model, kind = None, "team_recurrent"
    if args.checkpoint:
        from .policies import load_model
        model, kind = load_model(args.checkpoint, args.device)
    if args.paired:
        result = evaluate_paired(
            model, algorithm=kind, baseline=args.baseline, opponent=args.opponent,
            pairs=max(1, args.matches // 2), seed=args.seed, n_envs=args.n_envs,
        )
    else:
        result = evaluate_duo(
            model, algorithm=kind, baseline=args.baseline, opponent=args.opponent,
            matches=args.matches, seed=args.seed, n_envs=args.n_envs,
        )
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "outcomes"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
