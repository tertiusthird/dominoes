"""Treinamento Q-Learning estado-ação por mão (Deep Monte Carlo / Double-Q TD-lambda).

Inspirado em DouZero, adaptado ao Dominó Pernambucano em duplas:
- Os dois parceiros compartilham `TeamQNetwork` com memórias LSTM privadas reiniciadas
  em cada nova mão (incluindo redistribuições de 5 carros).
- Cada mão concluída gera um episódio curto com recompensa ΔW estimada dinamicamente
  por `MatchEquityEstimator` (atualizado periodicamente e monitorado por calibração).
- Suporta:
  * Deep Monte Carlo puro (`--td-lambda 1.0`) ou Double-Q TD(lambda) (`--td-lambda < 1.0`)
  * Replay buffer de mãos completas para maior eficiência amostral
  * Warm-start estilo DQfD (perda de margem supervisionada + regressão de retorno ΔW)
  * Exploração epsilon-greedy apenas nas escolhas reais (`len(legal) > 1`)
  * Avaliação pareada (Duplicate Dominoes) contra `counts` e `tactical`
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import signal
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from .bots import ModelPlayer, baseline_action, baseline_choices
from .game import Game, N_ACTIONS
from .match_equity import MatchEquityEstimator, score_snapshot
from .observation import observe
from .q_policy import TeamQAgent, TeamQNetwork, load_q, save_q
from .tactics import belief_targets, public_features


def _get_cached_player(cache: dict[str, ModelPlayer], path: str) -> ModelPlayer:
    if path not in cache:
        cache[path] = ModelPlayer(path, device="cpu")
    return cache[path]


_Q_WORKER_NET: TeamQNetwork | None = None
_Q_WORKER_CACHE: dict[str, ModelPlayer] = {}


def _q_worker_init(hidden_size: int, action_emb_dim: int):
    global _Q_WORKER_NET, _Q_WORKER_CACHE
    torch.set_num_threads(1)
    _Q_WORKER_NET = TeamQNetwork(hidden_size, action_emb_dim).to("cpu").eval()
    _Q_WORKER_CACHE = {}


def _q_worker_collect(task: tuple):
    state_dict, equity_table, matches, seed_start, epsilon, opponent, teacher, league, league_fraction = task
    assert _Q_WORKER_NET is not None
    _Q_WORKER_NET.load_state_dict(state_dict)
    est = MatchEquityEstimator()
    est.table = equity_table
    hands, outcomes, hand_records = collect_q_hands(
        _Q_WORKER_NET,
        matches=matches,
        seed_start=seed_start,
        device="cpu",
        epsilon=epsilon,
        opponent=opponent,
        teacher=teacher,
        league=league,
        league_fraction=league_fraction,
        league_cache=_Q_WORKER_CACHE,
        equity_estimator=est,
        return_records=True,
    )
    return hands, outcomes, hand_records


def _sample_q_league(league: list[str], rng: np.random.Generator) -> str:
    if len(league) > 3 and rng.random() < 0.5:
        return str(rng.choice(league[-3:]))
    return str(rng.choice(league))


def _pick_opponent(opponent: str, rng: np.random.Generator) -> str:
    if opponent == "mix":
        return "tactical" if rng.random() < 0.5 else "counts"
    return opponent


@torch.no_grad()
def collect_q_hands(
    policy: TeamQNetwork,
    *,
    matches: int,
    seed_start: int,
    device: str,
    epsilon: float = 0.1,
    opponent: str = "counts",
    teacher: str | None = None,
    league: list[str] | None = None,
    league_fraction: float = 0.30,
    league_cache: dict[str, ModelPlayer] | None = None,
    equity_estimator: MatchEquityEstimator | None = None,
    return_records: bool = False,
):
    """Coleta partidas completas em dupla, segmentadas em episódios independentes por mão."""
    policy.eval()
    if equity_estimator is None:
        equity_estimator = MatchEquityEstimator()
    if league_cache is None:
        league_cache = {}

    games = [Game(seed_start + i) for i in range(matches)]
    teams = [(seed_start + i) % 2 for i in range(matches)]
    rngs = [np.random.default_rng(seed_start + i + 10**9) for i in range(matches)]
    match_opponents = [_pick_opponent(opponent, rngs[i]) for i in range(matches)]

    active_traj = [{s: [] for s in range(4) if s % 2 == teams[i]} for i in range(matches)]
    hand_episodes: list[dict] = []
    match_hand_records: list[list[tuple[tuple, dict]]] = [[] for _ in range(matches)]
    hand_start_snap = [score_snapshot(g) for g in games]
    hand_start_round = [g.round_number for g in games]
    hand_start_res_len = [len(g.results) for g in games]

    hidden = torch.zeros(1, matches * 2, policy.hidden_size, device=device)
    cell = torch.zeros_like(hidden)

    frozen_paths: dict[int, str] = {}
    frozen_states: dict[tuple[int, int], tuple] = {}
    frozen_rounds: dict[tuple[int, int], int] = {}
    if league:
        for i in range(matches):
            if rngs[i].random() < league_fraction:
                frozen_paths[i] = _sample_q_league(league, rngs[i])

    def _flush_hand(i: int, game: Game):
        after_snap = score_snapshot(game)
        new_results = game.results[hand_start_res_len[i]:]
        if new_results:
            for res in new_results:
                match_hand_records[i].append((hand_start_snap[i], res))
            reward = equity_estimator.hand_reward(hand_start_snap[i], after_snap, teams[i])
        else:
            reward = 0.0
        for seat, rows in active_traj[i].items():
            if rows:
                hand_episodes.append({
                    "rows": rows,
                    "result": float(reward),
                    "seed": seed_start + i,
                    "seat": seat,
                    "round": hand_start_round[i],
                    "from_teacher": teacher is not None,
                })
                active_traj[i][seat] = []
        hidden[:, 2 * i:2 * i + 2].zero_()
        cell[:, 2 * i:2 * i + 2].zero_()
        hand_start_snap[i] = after_snap
        hand_start_round[i] = game.round_number
        hand_start_res_len[i] = len(game.results)

    def _frozen_act(i: int, game: Game, obs: np.ndarray) -> int:
        player = _get_cached_player(league_cache, frozen_paths[i])
        seat = game.actor
        key = (i, seat)
        rph = getattr(player.model, "reset_per_hand", False)
        if key not in frozen_states or (rph and frozen_rounds.get(key) != game.round_number):
            frozen_states.pop(key, None)
        frozen_rounds[key] = game.round_number
        local_states = {}
        if key in frozen_states:
            local_states[seat] = frozen_states[key]
        player.states = local_states
        act = player.act(obs, seat, deterministic=True)
        if seat in local_states:
            frozen_states[key] = local_states[seat]
        return act

    while True:
        pending = []
        for i, game in enumerate(games):
            while not game.finished and game.actor % 2 != teams[i]:
                obs = observe(game, game.actor)
                action = (_frozen_act(i, game, obs) if i in frozen_paths
                          else baseline_action(obs, match_opponents[i], rngs[i]))
                game.act(action)
                if game.round_number != hand_start_round[i] or game.finished:
                    _flush_hand(i, game)
            if not game.finished:
                if game.round_number != hand_start_round[i]:
                    _flush_hand(i, game)
                seat = game.actor
                obs = observe(game, seat)
                summary, candidates = public_features(obs)
                pending.append((i, seat, obs, summary, candidates, belief_targets(game, seat)))
        if not pending:
            break
        indices = torch.as_tensor([2 * i + seat // 2 for i, seat, *_ in pending], device=device)
        obs_t, sum_t, cand_t = [
            torch.as_tensor(np.stack([row[j] for row in pending]), device=device)
            for j in (2, 3, 4)
        ]
        q_vals, _, states = policy(
            obs_t[:, None], sum_t[:, None], cand_t[:, None],
            (hidden[:, indices], cell[:, indices]),
        )
        hidden[:, indices], cell[:, indices] = states
        greedy_actions = q_vals[:, 0].argmax(dim=-1).cpu().numpy()

        for k, (i, seat, obs, summary, candidates, b_target) in enumerate(pending):
            legal = np.flatnonzero(obs[-N_ACTIONS:] > 0.5)
            teacher_mask = None
            if teacher:
                t_choices = baseline_choices(obs, teacher, rng=rngs[i])
                action = int(rngs[i].choice(t_choices))
                teacher_mask = np.zeros(N_ACTIONS, dtype=np.bool_)
                teacher_mask[t_choices] = True
            elif len(legal) > 1 and rngs[i].random() < epsilon:
                action = int(rngs[i].choice(legal))
            else:
                action = int(greedy_actions[k])
            active_traj[i][seat].append((obs, summary, candidates, action, b_target, teacher_mask))
            games[i].act(action)
            if games[i].round_number != hand_start_round[i] or games[i].finished:
                _flush_hand(i, games[i])

    outcomes = []
    flat_records = []
    for i, game in enumerate(games):
        won = game.winner == teams[i]
        for before_snap, res in match_hand_records[i]:
            equity_estimator.observe_hand(before_snap, res, teams[i], match_won=won)
            if return_records:
                flat_records.append((before_snap, res, teams[i], won))
        outcomes.append({
            "win": won,
            "hands": game.round_number,
            "actions": len(game.actions),
            "kinds": dict(Counter(r["kind"] for r in game.results)),
        })
    if return_records:
        return hand_episodes, outcomes, flat_records
    return hand_episodes, outcomes


def _collate_hands(episodes: list[dict], device: str) -> dict[str, torch.Tensor]:
    lengths = [len(e["rows"]) for e in episodes]
    maximum = max(lengths)
    valid = np.arange(maximum)[None, :] < np.asarray(lengths)[:, None]

    obs_buf = np.zeros((len(episodes), maximum, *episodes[0]["rows"][0][0].shape), dtype=np.float32)
    sum_buf = np.zeros((len(episodes), maximum, *episodes[0]["rows"][0][1].shape), dtype=np.float32)
    cand_buf = np.zeros((len(episodes), maximum, *episodes[0]["rows"][0][2].shape), dtype=np.float32)
    act_buf = np.zeros((len(episodes), maximum), dtype=np.int64)
    bel_buf = np.zeros((len(episodes), maximum, 3, 7), dtype=np.float32)
    tmask_buf = np.zeros((len(episodes), maximum, N_ACTIONS), dtype=np.bool_)
    has_tmask = np.zeros((len(episodes), maximum), dtype=np.bool_)
    res_buf = np.zeros((len(episodes),), dtype=np.float32)

    for i, ep in enumerate(episodes):
        res_buf[i] = float(ep["result"])
        for j, (o, s, c, a, b, tm) in enumerate(ep["rows"]):
            obs_buf[i, j] = o
            sum_buf[i, j] = s
            cand_buf[i, j] = c
            act_buf[i, j] = a
            bel_buf[i, j] = b
            if tm is not None:
                tmask_buf[i, j] = tm
                has_tmask[i, j] = True

    return {
        "valid": torch.as_tensor(valid, device=device),
        "lengths": torch.as_tensor(lengths, dtype=torch.long, device=device),
        "obs": torch.as_tensor(obs_buf, device=device),
        "summary": torch.as_tensor(sum_buf, device=device),
        "candidates": torch.as_tensor(cand_buf, device=device),
        "action": torch.as_tensor(act_buf, device=device),
        "belief": torch.as_tensor(bel_buf, device=device),
        "teacher_mask": torch.as_tensor(tmask_buf, device=device),
        "has_teacher": torch.as_tensor(has_tmask, device=device),
        "result": torch.as_tensor(res_buf, device=device),
    }


def compute_q_targets(
    q_online: torch.Tensor,
    q_target: torch.Tensor,
    valid: torch.Tensor,
    lengths: torch.Tensor,
    result: torch.Tensor,
    td_lambda: float,
) -> torch.Tensor:
    """Calcula alvos Deep Monte Carlo (td_lambda=1) ou Double-Q TD(lambda) por mão."""
    bsz, max_t, _ = q_online.shape
    targets = torch.zeros((bsz, max_t), dtype=q_online.dtype, device=q_online.device)
    if td_lambda >= 1.0 - 1e-6:
        # Deep Monte Carlo puro: todos os turnos da mão miram o retorno real ΔW da mão.
        return result[:, None].expand(bsz, max_t)

    # Double-Q bootstrap: ação escolhida pela rede online, valor avaliado pela rede alvo.
    best_next_actions = q_online.argmax(dim=-1)  # (B, T)
    v_next_all = q_target.gather(-1, best_next_actions.unsqueeze(-1)).squeeze(-1)  # (B, T)
    for i in range(bsz):
        L = int(lengths[i].item())
        g = result[i]
        targets[i, L - 1] = g
        for t in range(L - 2, -1, -1):
            g = (1.0 - td_lambda) * v_next_all[i, t + 1] + td_lambda * g
            targets[i, t] = g
    return targets


def q_update_step(
    policy: TeamQNetwork,
    target_policy: TeamQNetwork,
    optimizer: torch.optim.Optimizer,
    episodes: list[dict],
    *,
    device: str,
    td_lambda: float = 1.0,
    belief_coef: float = 0.05,
    margin_coef: float = 0.0,
    margin: float = 0.15,
    tau: float = 0.01,
    choice_weight: float = 2.0,
) -> dict[str, float]:
    policy.train()
    target_policy.eval()
    data = _collate_hands(episodes, device)
    valid = data["valid"]
    legal = data["obs"][..., -N_ACTIONS:] > 0.5
    choices = valid & (legal.sum(dim=-1) > 1)

    q_all, belief_logits, _ = policy(data["obs"], data["summary"], data["candidates"])
    q_taken = q_all.gather(-1, data["action"].unsqueeze(-1)).squeeze(-1)

    with torch.no_grad():
        q_targ_all, _, _ = target_policy(data["obs"], data["summary"], data["candidates"])
        targets = compute_q_targets(
            q_all.detach(), q_targ_all, valid, data["lengths"], data["result"], td_lambda
        )

    # Huber/SmoothL1 ponderando decisões reais acima dos passos forçados.
    td_err = F.smooth_l1_loss(q_taken, targets, reduction="none", beta=0.5)
    weights = torch.where(choices, torch.full_like(td_err, choice_weight), torch.ones_like(td_err))
    weights = weights * valid.to(td_err.dtype)
    q_loss = (td_err * weights).sum() / weights.sum().clamp_min(1.0)

    belief_loss = F.binary_cross_entropy_with_logits(belief_logits[valid], data["belief"][valid])

    # Perda de margem estilo DQfD opcional para warm-start supervisionado.
    margin_loss = q_loss.new_tensor(0.0)
    sup_acc = 0.0
    sup_mask = choices & data["has_teacher"]
    if margin_coef > 0.0 and sup_mask.any():
        tmask = data["teacher_mask"]  # (B, T, 60)
        # Melhor Q entre ações do professor vs melhor Q + margem entre ações fora do professor.
        q_teacher_best = q_all.masked_fill(~tmask, -1e8).max(dim=-1).values
        non_teacher_legal = legal & ~tmask
        has_other = sup_mask & non_teacher_legal.any(dim=-1)
        if has_other.any():
            q_other_best = (q_all + margin).masked_fill(~non_teacher_legal, -1e8).max(dim=-1).values
            hinge = F.relu(q_other_best - q_teacher_best)
            margin_loss = hinge[has_other].mean()
            pred_best = q_all.argmax(dim=-1)
            correct = tmask.gather(-1, pred_best.unsqueeze(-1)).squeeze(-1)
            sup_acc = float(correct[sup_mask].float().mean().item())

    loss = q_loss + belief_coef * belief_loss + margin_coef * margin_loss
    if not torch.isfinite(loss):
        raise FloatingPointError("Perda Q não finita; atualização rejeitada")

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    optimizer.step()

    # Atualização Polyak da rede alvo.
    with torch.no_grad():
        for p, tp in zip(policy.parameters(), target_policy.parameters()):
            tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

        y = targets[valid]
        y_pred = q_taken[valid]
        var_y = y.var(unbiased=False)
        ev = float(1.0 - (y - y_pred).var(unbiased=False) / var_y) if var_y > 1e-8 else 0.0
        # Spread médio entre melhor e pior ação legal nas escolhas reais.
        if choices.any():
            q_max = q_all.max(dim=-1).values
            q_min = q_all.masked_fill(~legal, 1e8).min(dim=-1).values
            q_spread = float((q_max - q_min)[choices].mean().item())
        else:
            q_spread = 0.0

    return {
        "train/q_loss": float(q_loss.item()),
        "train/belief_bce": float(belief_loss.item()),
        "train/margin_loss": float(margin_loss.item()),
        "train/teacher_acc": float(sup_acc),
        "train/grad_norm": float(grad_norm.item()),
        "train/explained_variance": ev,
        "train/q_spread": q_spread,
        "train/q_mean": float(q_taken[valid].mean().item()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--matches", type=int, default=50_000)
    parser.add_argument("--hours", type=float, default=1.0)
    parser.add_argument("--batch-matches", type=int, default=64,
                        help="partidas coletadas antes de cada rodada de atualizações Q")
    parser.add_argument("--updates-per-batch", type=int, default=8,
                        help="passos de gradiente no replay buffer por lote coletado")
    parser.add_argument("--sequence-batch", type=int, default=128,
                        help="mãos por minibatch de atualização Q")
    parser.add_argument("--replay-capacity", type=int, default=16_384,
                        help="capacidade máxima do replay buffer (em mãos)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--action-emb-dim", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--lr-schedule", choices=["constant", "cosine"], default="constant")
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--td-lambda", type=float, default=1.0,
                        help="1.0 = Deep Monte Carlo puro; <1.0 = Double-Q TD(lambda)")
    parser.add_argument("--tau", type=float, default=0.02)
    parser.add_argument("--belief-coef", type=float, default=0.05)
    parser.add_argument("--eps-start", type=float, default=0.20)
    parser.add_argument("--eps-end", type=float, default=0.03)
    parser.add_argument("--eval-temperature", type=float, default=0.05)
    parser.add_argument("--opponent", choices=["counts", "tactical", "search", "high", "random", "mix"], default="counts")
    parser.add_argument("--teacher", choices=["search", "counts", "tactical", "pimc"], default="search")
    parser.add_argument("--workers", type=int, default=1, help="workers CPU paralelos para coleta")
    parser.add_argument("--warm-start", help="carrega pesos de um checkpoint team_q para nova sessão")
    parser.add_argument("--imitation-matches", type=int, default=512)
    parser.add_argument("--imitation-steps", type=int, default=300)
    parser.add_argument("--margin-coef", type=float, default=1.0)
    parser.add_argument("--margin", type=float, default=0.15)
    parser.add_argument("--equity-update-every", type=int, default=512)
    parser.add_argument("--eval-every", type=int, default=2048)
    parser.add_argument("--eval-matches", type=int, default=1024)
    parser.add_argument("--test-matches", type=int, default=4096)
    parser.add_argument("--paired-eval", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--league", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--league-fraction", type=float, default=0.30)
    parser.add_argument("--initial-league", nargs="*", default=[])
    parser.add_argument("--benchmark-checkpoint", help="checkpoint congelado avaliado como régua fixa")
    parser.add_argument("--tensorboard-logdir", default="runs/tensorboard/team_q")
    parser.add_argument("--resume")
    args = parser.parse_args()

    if min(args.matches, args.batch_matches, args.sequence_batch, args.replay_capacity,
           args.eval_every, args.eval_matches, args.test_matches) < 1:
        parser.error("Contagens devem ser positivas")
    if not 0.0 <= args.td_lambda <= 1.0 or args.hours <= 0:
        parser.error("td-lambda deve estar em [0,1] e hours > 0")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "latest.pt").exists() and not args.resume:
        parser.error("Diretório já contém um treino; use --resume ou outro --output")

    config = vars(args).copy()
    matches = timesteps = 0
    equity_estimator = MatchEquityEstimator()

    if args.resume:
        agent, checkpoint = load_q(args.resume, args.device)
        policy = agent.policy
        target_policy = copy.deepcopy(policy).to(args.device).eval()
        if checkpoint.get("target_policy"):
            target_policy.load_state_dict(checkpoint["target_policy"])
        matches, timesteps = checkpoint["matches"], checkpoint["timesteps"]
        if checkpoint.get("equity_state"):
            equity_estimator.load_state_dict(checkpoint["equity_state"])
    elif args.warm_start:
        agent, checkpoint = load_q(args.warm_start, args.device)
        policy = agent.policy
        target_policy = copy.deepcopy(policy).to(args.device).eval()
        if checkpoint.get("equity_state"):
            equity_estimator.load_state_dict(checkpoint["equity_state"])
    else:
        policy = TeamQNetwork(args.hidden_size, args.action_emb_dim).to(args.device)
        target_policy = copy.deepcopy(policy).to(args.device).eval()

    optimizer = torch.optim.Adam(policy.parameters(), lr=args.learning_rate, eps=1e-5)
    if args.resume and checkpoint.get("optimizer"):
        optimizer.load_state_dict(checkpoint["optimizer"])

    writer = SummaryWriter(str(Path(args.tensorboard_logdir) / out.name), flush_secs=5)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    (out / "train.pid").write_text(str(os.getpid()))
    writer.add_text("configuration", json.dumps(config, indent=2))

    started = time.perf_counter()
    initial_matches = matches
    stopped = False
    best = -1.0
    initial_league_anchors = [str(Path(p).resolve()) for p in args.initial_league]
    league: list[str] = list(dict.fromkeys(initial_league_anchors))
    league_cache: dict[str, ModelPlayer] = {}
    replay: deque[dict] = deque(maxlen=args.replay_capacity)
    benchmark_tuple = None
    if args.benchmark_checkpoint:
        from .policies import load_model
        b_model, b_alg = load_model(args.benchmark_checkpoint, args.device)
        benchmark_tuple = ("benchmark", b_model, b_alg)

    def stop(*_):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def emit(event: str, **values):
        payload = dict(
            event=event, matches=matches, timesteps=timesteps,
            elapsed_seconds=time.perf_counter() - started, wall_time=time.time(), **values
        )
        with (out / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(payload) + "\n")
        print(json.dumps(payload), flush=True)
        for key, value in values.items():
            if isinstance(value, (float, int)):
                writer.add_scalar(key, value, matches)
        writer.flush()

    def save(name: str):
        save_q(
            policy, out / name, config=config, optimizer=optimizer,
            target_policy=target_policy, matches=matches, timesteps=timesteps,
            equity_state=equity_estimator.state_dict(),
        )

    def evaluate_current(final: bool = False):
        nonlocal best
        from .team_evaluate import evaluate_team
        agent = TeamQAgent(policy, device=args.device, temperature=args.eval_temperature)
        result = evaluate_team(
            agent,
            algorithm="team_q",
            matches=args.test_matches if final else args.eval_matches,
            seed=9_000_000 if final else 8_000_000,
            n_envs=min(32, max(8, args.batch_matches)),
            benchmark=benchmark_tuple,
            paired=args.paired_eval,
            include_outcomes=final,
        )
        if final:
            (out / "independent_test.json").write_text(json.dumps(result, indent=2))
        else:
            emit("evaluation", **result)
            for opp, m in result["opponents"].items():
                writer.add_scalar(f"evaluation/duo_vs_{opp}/win_rate", m["win_rate"], matches)
                writer.add_scalar(f"evaluation/duo_vs_{opp}/ci95_lower", m["win_rate_ci95"][0], matches)
                writer.add_scalar(f"evaluation/duo_vs_{opp}/ci95_upper", m["win_rate_ci95"][1], matches)
            if "benchmark" in result["opponents"]:
                score = 0.5 * result["opponents"]["benchmark"]["win_rate"] + 0.5 * result["opponents"]["tactical"]["win_rate"]
            else:
                score = result["opponents"]["counts"]["win_rate"]
            if score > best:
                best = score
                save("best")
        return result

    executor = None
    if args.workers > 1:
        executor = ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=mp.get_context("spawn"),
            initializer=_q_worker_init,
            initargs=(args.hidden_size, args.action_emb_dim),
        )

    def run_collect(size: int, seed_start: int, epsilon: float, opp: str, teacher=None, use_league=None):
        if executor is None or size < args.workers:
            return collect_q_hands(
                policy,
                matches=size,
                seed_start=seed_start,
                device=args.device,
                epsilon=epsilon,
                opponent=opp,
                teacher=teacher,
                league=use_league,
                league_fraction=args.league_fraction,
                league_cache=league_cache,
                equity_estimator=equity_estimator,
            )
        cpu_state = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
        eq_table = equity_estimator.table.copy()
        w = min(args.workers, size)
        base_chunk, rem = divmod(size, w)
        tasks = []
        cursor = 0
        for idx in range(w):
            chunk = base_chunk + (1 if idx < rem else 0)
            tasks.append((cpu_state, eq_table, chunk, seed_start + cursor, epsilon, opp, teacher, use_league, args.league_fraction))
            cursor += chunk
        all_hands, all_outcomes = [], []
        for hands_c, outs_c, recs_c in executor.map(_q_worker_collect, tasks):
            all_hands.extend(hands_c)
            all_outcomes.extend(outs_c)
            for before_snap, res, tm, won in recs_c:
                equity_estimator.observe_hand(before_snap, res, tm, match_won=won)
        return all_hands, all_outcomes

    try:
        emit("started", device=args.device, td_lambda=args.td_lambda, workers=args.workers)

        # Warm-start opcional estilo DQfD (margem supervisionada + regressão de retorno ΔW).
        if args.imitation_matches > 0 and not args.resume and not args.warm_start:
            demos: list[dict] = []
            for offset in range(0, args.imitation_matches, args.batch_matches):
                if stopped:
                    break
                size = min(args.batch_matches, args.imitation_matches - offset)
                hands, _ = run_collect(
                    size,
                    seed_start=25_000_000 + args.seed * 100_000 + offset,
                    epsilon=0.0,
                    opp="counts",
                    teacher=args.teacher,
                )
                demos.extend(hands)
                emit("collection", collected_matches=min(offset + size, args.imitation_matches),
                     collected_hands=len(demos))
            if demos and not stopped:
                replay.extend(demos)
                im_opt = torch.optim.Adam(policy.parameters(), lr=max(args.learning_rate, 1e-3), eps=1e-5)
                step_stats = []
                for step_i in range(1, args.imitation_steps + 1):
                    if stopped:
                        break
                    idx = rng.integers(0, len(demos), size=min(args.sequence_batch, len(demos)))
                    batch_eps = [demos[int(k)] for k in idx]
                    st = q_update_step(
                        policy, target_policy, im_opt, batch_eps,
                        device=args.device, td_lambda=1.0, belief_coef=args.belief_coef,
                        margin_coef=args.margin_coef, margin=args.margin, tau=0.05,
                    )
                    step_stats.append(st)
                    if step_i % max(1, args.imitation_steps // 5) == 0 or step_i == args.imitation_steps:
                        avg = {k: float(np.mean([s[k] for s in step_stats[-20:]])) for k in st}
                        emit("imitation", step=step_i, **avg)
                target_policy.load_state_dict(policy.state_dict())
                optimizer = torch.optim.Adam(policy.parameters(), lr=args.learning_rate, eps=1e-5)
                save("imitation")

        save("latest")
        if args.league:
            save("pool/step_000000000")
            league = list(dict.fromkeys([*initial_league_anchors, str((out / "pool" / "step_000000000").resolve())]))
        if not stopped:
            evaluate_current()

        next_eval = matches + args.eval_every
        next_equity_update = matches + args.equity_update_every

        while not stopped and matches < args.matches and time.perf_counter() - started < args.hours * 3600:
            prog = min(1.0, matches / max(1, args.matches))
            cos_mult = 0.5 * (1.0 + math.cos(math.pi * prog))
            eps = args.eps_end + (args.eps_start - args.eps_end) * cos_mult
            if args.lr_schedule == "cosine":
                cur_lr = args.learning_rate * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cos_mult)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
            size = min(args.batch_matches, args.matches - matches)
            hands, outcomes = run_collect(
                size,
                seed_start=args.seed * 1_000_000 + matches,
                epsilon=eps,
                opp=args.opponent,
                use_league=league if args.league else None,
            )
            replay.extend(hands)
            matches += len(outcomes)
            timesteps += sum(len(e["rows"]) for e in hands)

            buf_list = list(replay)
            upd_stats = []
            for _ in range(args.updates_per_batch):
                if len(buf_list) < 2:
                    break
                b_size = min(args.sequence_batch, len(buf_list))
                idx = rng.integers(0, len(buf_list), size=b_size)
                selected = [buf_list[int(k)] for k in idx]
                upd_stats.append(q_update_step(
                    policy, target_policy, optimizer, selected,
                    device=args.device, td_lambda=args.td_lambda,
                    belief_coef=args.belief_coef, margin_coef=0.0, tau=args.tau,
                ))

            avg_stats = ({k: float(np.mean([s[k] for s in upd_stats])) for k in upd_stats[0]}
                         if upd_stats else {})
            eq_metrics = {}
            if matches >= next_equity_update:
                eq_metrics = equity_estimator.recompute()
                next_equity_update = matches + args.equity_update_every

            elapsed = time.perf_counter() - started
            emit(
                "progress",
                matches_per_second=(matches - initial_matches) / elapsed,
                recent_win_rate=float(np.mean([o["win"] for o in outcomes])),
                epsilon=float(eps),
                current_lr=float(optimizer.param_groups[0]["lr"]),
                replay_hands=len(replay),
                hands_in_batch=len(hands),
                **avg_stats,
                **eq_metrics,
            )
            if matches >= next_eval:
                save("latest")
                evaluate_current()
                if args.league:
                    save(f"pool/step_{matches:09d}")
                    paths = sorted((out / "pool").glob("*.pt"))
                    selected_paths = paths[:2] + paths[-8:]
                    league = list(dict.fromkeys([*initial_league_anchors, *(str(p.with_suffix("")) for p in selected_paths)]))
                next_eval = matches + args.eval_every

        save("latest")
        if not stopped:
            result = evaluate_current(final=True)
            compact = {
                **result,
                "opponents": {
                    name: {k: v for k, v in item.items() if k != "outcomes"}
                    for name, item in result["opponents"].items()
                },
            }
            emit("final_evaluation", **compact)
        emit("finished", stop_reason="signal" if stopped else "matches" if matches >= args.matches else "time")
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
        save("latest")
        writer.close()


if __name__ == "__main__":
    main()
