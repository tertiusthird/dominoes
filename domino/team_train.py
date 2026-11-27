"""PPO em duplas: aprendizado por mão (com W dinâmico) ou por partida, memórias privadas,
crítico centralizado, aquecimento do crítico e âncora de KL decrescente para warm-start.

Cada lote contém partidas completas de uma versão fixa do ator. Os dois parceiros
geram trajetórias próprias; no modo `--hand-episodes` (padrão), cada mão gera um
episódio independente com recompensa ΔW estimada dinamicamente e reset de memória
LSTM em cada nova mão (inclusive redistribuições de 5 carros).
O crítico nunca alimenta o ator e não se consultam cartas futuras/RNG.
"""
from __future__ import annotations

import argparse
from collections import Counter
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
from .decision_ppo import actor_objective
from .game import Game, N_ACTIONS
from .match_equity import MatchEquityEstimator, score_snapshot
from .observation import observe
from .tactics import belief_targets, privileged_state, public_features
from .team_policy import TeamAgent, TeamPolicy, load_team, save_team, transfer_recurrent_actor


def _get_cached_player(cache: dict[str, ModelPlayer], path: str) -> ModelPlayer:
    if path not in cache:
        cache[path] = ModelPlayer(path, device="cpu")
    return cache[path]


_PPO_WORKER_NET: TeamPolicy | None = None
_PPO_WORKER_CACHE: dict[str, ModelPlayer] = {}


def _ppo_worker_init(hidden_size: int, input_mode: str):
    global _PPO_WORKER_NET, _PPO_WORKER_CACHE
    torch.set_num_threads(1)
    _PPO_WORKER_NET = TeamPolicy(hidden_size, input_mode=input_mode).to("cpu").eval()
    _PPO_WORKER_CACHE = {}


def _ppo_worker_collect(task: tuple):
    (state_dict, equity_table, matches, seed_start, opponent, centralized,
     teacher, league, league_fraction, hand_episodes, reset_per_hand) = task
    assert _PPO_WORKER_NET is not None
    _PPO_WORKER_NET.load_state_dict(state_dict)
    est = MatchEquityEstimator()
    est.table = equity_table
    episodes, outcomes, records = collect(
        _PPO_WORKER_NET,
        matches=matches,
        seed_start=seed_start,
        device="cpu",
        opponent=opponent,
        centralized=centralized,
        teacher=teacher,
        league=league,
        league_fraction=league_fraction,
        league_cache=_PPO_WORKER_CACHE,
        hand_episodes=hand_episodes,
        reset_per_hand=reset_per_hand,
        equity_estimator=est,
        return_records=True,
    )
    return episodes, outcomes, records


def _sample_league_path(league: list[str], rng: np.random.Generator) -> str:
    # 50% das vezes escolhe entre as 3 versões mais recentes; 50% uniforme no pool completo.
    if len(league) > 3 and rng.random() < 0.5:
        return str(rng.choice(league[-3:]))
    return str(rng.choice(league))


def _pick_ppo_opponent(opponent: str, rng: np.random.Generator) -> str:
    if opponent == "mix":
        return "tactical" if rng.random() < 0.5 else "counts"
    return opponent


@torch.no_grad()
def collect(
    policy: TeamPolicy,
    *,
    matches: int,
    seed_start: int,
    device: str,
    opponent: str = "counts",
    centralized: bool = True,
    teacher: str | None = None,
    league: list[str] | None = None,
    league_fraction: float = 0.30,
    league_cache: dict[str, ModelPlayer] | None = None,
    hand_episodes: bool = False,
    reset_per_hand: bool = False,
    equity_estimator: MatchEquityEstimator | None = None,
    return_records: bool = False,
):
    policy.eval()
    if equity_estimator is None:
        equity_estimator = MatchEquityEstimator()
    if league_cache is None:
        league_cache = {}

    games = [Game(seed_start + i) for i in range(matches)]
    teams = [(seed_start + i) % 2 for i in range(matches)]
    rngs = [np.random.default_rng(seed_start + i + 10**9) for i in range(matches)]
    match_opponents = [_pick_ppo_opponent(opponent, rngs[i]) for i in range(matches)]

    # Trajetórias ativas: no modo hand_episodes são fechadas a cada nova mão/redistribuição.
    active_traj = [{s: [] for s in range(4) if s % 2 == teams[i]} for i in range(matches)]
    completed_hand_episodes: list[dict] = []
    # Registro de mãos resolvidas por partida para atualizar W + calibração ao fim da partida.
    match_hand_records: list[list[tuple[tuple, dict]]] = [[] for _ in range(matches)]
    hand_start_snap = [score_snapshot(g) for g in games]
    hand_start_round = [g.round_number for g in games]
    hand_start_res_len = [len(g.results) for g in games]

    hidden = torch.zeros(1, matches * 2, policy.hidden_size, device=device)
    cell = torch.zeros_like(hidden)

    # Adversários congelados do league (reutilizando instâncias em cache!).
    frozen_paths: dict[int, str] = {}
    frozen_states: dict[tuple[int, int], tuple] = {}
    frozen_rounds: dict[tuple[int, int], int] = {}
    if league:
        for i in range(matches):
            if rngs[i].random() < league_fraction:
                frozen_paths[i] = _sample_league_path(league, rngs[i])

    def _flush_hand(i: int, game: Game):
        """Fecha a mão anterior do jogo `i` (nova mão, redistribuição ou fim da partida)."""
        after_snap = score_snapshot(game)
        new_results = game.results[hand_start_res_len[i]:]
        if new_results:
            # Pode haver mais de um resultado se ocorreu six_doubles consecutivo.
            for res in new_results:
                match_hand_records[i].append((hand_start_snap[i], res))
            reward = equity_estimator.hand_reward(hand_start_snap[i], after_snap, teams[i])
        else:
            # Redistribuição (REDEAL) sem mudança de placar/saída.
            reward = 0.0

        if hand_episodes:
            for seat, rows in active_traj[i].items():
                if rows:
                    completed_hand_episodes.append({
                        "rows": rows,
                        "result": float(reward),
                        "seed": seed_start + i,
                        "seat": seat,
                        "round": hand_start_round[i],
                    })
                    active_traj[i][seat] = []

        if reset_per_hand or hand_episodes:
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
        # Mantém estados isolados por (jogo, assento) mesmo reutilizando o mesmo ModelPlayer.
        local_states = {}
        if key in frozen_states:
            local_states[seat] = frozen_states[key]
        player.states = local_states
        act = player.act(obs, seat, deterministic=False)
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
                private = privileged_state(game, seat) if centralized else np.zeros(140, np.float32)
                pending.append((i, seat, obs, summary, candidates, private, belief_targets(game, seat)))
        if not pending:
            break
        indices = torch.as_tensor([2 * i + seat // 2 for i, seat, *_ in pending], device=device)
        obs_t, sum_t, cand_t, priv_t = [
            torch.as_tensor(np.stack([row[j] for row in pending]), device=device)
            for j in (2, 3, 4, 5)
        ]
        logits, _, states = policy.forward_actor(
            obs_t[:, None], sum_t[:, None], cand_t[:, None],
            (hidden[:, indices], cell[:, indices]),
        )
        hidden[:, indices], cell[:, indices] = states
        distribution = torch.distributions.Categorical(logits=logits[:, 0])
        if teacher:
            teacher_sets = [baseline_choices(row[2], teacher, rng=rngs[row[0]]) for row in pending]
            actions = torch.as_tensor(
                [int(rngs[row[0]].choice(choices)) for row, choices in zip(pending, teacher_sets)],
                device=device,
            )
        else:
            teacher_sets = [None] * len(pending)
            actions = distribution.sample()
        values = policy.values(obs_t, sum_t, priv_t).cpu().numpy()
        logp = distribution.log_prob(actions).cpu().numpy()
        actions_np = actions.cpu().numpy()
        for k, (i, seat, obs, summary, candidates, private, target) in enumerate(pending):
            t_mask = None
            if teacher_sets[k] is not None:
                t_mask = np.zeros(N_ACTIONS, dtype=np.bool_)
                t_mask[teacher_sets[k]] = True
            active_traj[i][seat].append((
                obs, summary, candidates, private, int(actions_np[k]),
                float(logp[k]), float(values[k]), target, t_mask,
            ))
            games[i].act(int(actions_np[k]))
            if games[i].round_number != hand_start_round[i] or games[i].finished:
                _flush_hand(i, games[i])

    episodes: list[dict] = []
    outcomes: list[dict] = []
    flat_records = []
    for i, game in enumerate(games):
        won = game.winner == teams[i]
        result = 1.0 if won else -1.0
        for before_snap, res in match_hand_records[i]:
            equity_estimator.observe_hand(before_snap, res, teams[i], match_won=won)
            if return_records:
                flat_records.append((before_snap, res, teams[i], won))
        if not hand_episodes:
            for seat, rows in active_traj[i].items():
                if rows:
                    episodes.append({"rows": rows, "result": result, "seed": seed_start + i, "seat": seat})
        outcomes.append({
            "win": won,
            "hands": game.round_number,
            "actions": len(game.actions),
            "kinds": dict(Counter(r["kind"] for r in game.results)),
        })

    if hand_episodes:
        episodes = completed_hand_episodes
    if return_records:
        return episodes, outcomes, flat_records
    return episodes, outcomes


def gae(values, result: float, lam: float):
    """Gamma=1; sequência termina junto com a mão (ou partida no modo match)."""
    advantages = np.empty(len(values), np.float32)
    following, running = 0.0, 0.0
    for index in reversed(range(len(values))):
        reward = result if index == len(values) - 1 else 0.0
        running = reward + following - values[index] + lam * running
        advantages[index] = running
        following = values[index]
    return advantages, advantages + np.asarray(values, dtype=np.float32)


def batch(episodes, device, lam: float):
    lengths = [len(e["rows"]) for e in episodes]
    maximum = max(lengths)
    valid = np.arange(maximum)[None, :] < np.array(lengths)[:, None]
    result = {"valid": torch.as_tensor(valid, device=device)}
    names = ("obs", "summary", "candidates", "private", "action", "old_logp", "old_value", "belief")
    for column, name in enumerate(names):
        sample = np.asarray(episodes[0]["rows"][0][column])
        storage = np.zeros((len(episodes), maximum, *sample.shape),
                           dtype=np.int64 if name == "action" else np.float32)
        for i, episode in enumerate(episodes):
            storage[i, :lengths[i]] = np.asarray([row[column] for row in episode["rows"]])
        result[name] = torch.as_tensor(storage, device=device)
    adv, returns = np.zeros(valid.shape, np.float32), np.zeros(valid.shape, np.float32)
    for i, e in enumerate(episodes):
        adv[i, :lengths[i]], returns[i, :lengths[i]] = gae([row[6] for row in e["rows"]], e["result"], lam)
    result["advantage"] = torch.as_tensor(adv, device=device)
    result["returns"] = torch.as_tensor(returns, device=device)
    return result


def build_optimizer(policy: TeamPolicy, lr: float, actor_lr_scale: float = 1.0) -> torch.optim.Optimizer:
    actor_params = [p for name, p in policy.named_parameters() if not name.startswith("critic.")]
    critic_params = list(policy.critic.parameters())
    return torch.optim.Adam([
        {"params": actor_params, "lr": lr * actor_lr_scale},
        {"params": critic_params, "lr": lr},
    ], eps=1e-5)


def update(
    policy: TeamPolicy,
    optimizer: torch.optim.Optimizer,
    episodes: list[dict],
    args,
    rng: np.random.Generator,
    *,
    supervised: bool = False,
    critic_only: bool = False,
    ref_policy: TeamPolicy | None = None,
    kl_ref_weight: float = 0.0,
):
    if not episodes:
        return {}
    policy.train()
    metrics = []
    stop = False
    for _ in range(args.epochs):
        order = rng.permutation(len(episodes))
        for start in range(0, len(order), args.sequence_batch):
            selected = [episodes[i] for i in order[start:start + args.sequence_batch]]
            data = batch(selected, args.device, args.gae_lambda)
            valid = data["valid"]
            choices = valid & (data["obs"][..., -N_ACTIONS:].sum(-1) > 1)
            logits, belief_logits, _ = policy.forward_actor(data["obs"], data["summary"], data["candidates"])
            distribution = torch.distributions.Categorical(logits=logits)
            logp = distribution.log_prob(data["action"])

            kl_to_ref = logits.new_tensor(0.0)
            sup_acc = 0.0
            if supervised:
                targets = torch.zeros_like(logits)
                for i, episode in enumerate(selected):
                    for j, row in enumerate(episode["rows"]):
                        if len(row) > 8 and row[8] is not None:
                            ids = np.flatnonzero(row[8])
                        else:
                            ids = baseline_choices(row[0], args.teacher, rng=rng)
                        targets[i, j, ids] = 1.0 / len(ids)
                cross_entropy = -(targets * logits.log_softmax(-1)).sum(-1)
                actor = cross_entropy[choices].mean() if choices.any() else logits.sum() * 0
                entropy_loss = -distribution.entropy()[choices].mean() if choices.any() else actor * 0
                kl = clipped = actor.detach() * 0
                if choices.any():
                    pred_best = logits.argmax(dim=-1, keepdim=True)
                    correct = (targets.gather(-1, pred_best).squeeze(-1) > 0)
                    sup_acc = float(correct[choices].float().mean().item())
            else:
                actor, entropy_loss, kl, clipped = actor_objective(
                    logp, data["old_logp"], distribution.entropy(), data["advantage"], choices
                )
                if ref_policy is not None and kl_ref_weight > 0.0 and choices.any():
                    with torch.no_grad():
                        ref_logits, _, _ = ref_policy.forward_actor(data["obs"], data["summary"], data["candidates"])
                        ref_probs = ref_logits.softmax(-1)
                        ref_log_probs = ref_logits.log_softmax(-1)
                    cur_log_probs = logits.log_softmax(-1)
                    # KL(pi_ref || pi_cur) mascarado apenas nas escolhas reais.
                    kl_vec = (ref_probs * (ref_log_probs - cur_log_probs)).sum(-1)
                    kl_to_ref = kl_vec[choices].mean()

            values = policy.values(data["obs"], data["summary"], data["private"])
            target_returns = data["returns"]
            if supervised or critic_only:
                target_returns = torch.as_tensor(
                    [e["result"] for e in selected], device=args.device, dtype=torch.float32
                )[:, None].expand_as(values)
            value_loss = ((values - target_returns) ** 2)[valid].mean()
            auxiliary = F.binary_cross_entropy_with_logits(belief_logits[valid], data["belief"][valid])

            if not supervised and not critic_only and kl > 0.045:
                stop = True
                break

            if critic_only:
                loss = 0.5 * value_loss
            else:
                loss = (
                    actor
                    + args.ent_coef * entropy_loss
                    + 0.5 * value_loss
                    + args.belief_coef * auxiliary
                    + kl_ref_weight * kl_to_ref
                )
            if not torch.isfinite(loss):
                raise FloatingPointError("Perda não finita; atualização rejeitada")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            actor_grad = torch.nn.utils.clip_grad_norm_(
                [p for name, p in policy.named_parameters() if not name.startswith("critic.")], 0.5
            )
            critic_grad = torch.nn.utils.clip_grad_norm_(policy.critic.parameters(), 0.5)
            optimizer.step()

            # Variância explicada do crítico no minibatch atual.
            with torch.no_grad():
                y = target_returns[valid]
                y_pred = values[valid]
                var_y = y.var(unbiased=False)
                ev = float(1.0 - (y - y_pred).var(unbiased=False) / var_y) if var_y > 1e-8 else 0.0

            metrics.append([
                actor.item(), value_loss.item(), -entropy_loss.item(), kl.item(), clipped.item(),
                auxiliary.item(), actor_grad.item(), critic_grad.item(),
                choices.sum().item(), valid.sum().item(), float(kl_to_ref.item()), ev, sup_acc,
            ])
        if stop:
            break
    if not metrics:
        return {"train/early_stop_kl": 1.0}
    vals = np.mean(metrics, axis=0)
    names = (
        "actor_loss", "value_loss", "choice_entropy", "approx_kl", "clip_fraction", "belief_bce",
        "actor_grad_norm", "critic_grad_norm", "choice_samples", "valid_samples",
        "kl_to_ref", "explained_variance", "teacher_acc",
    )
    return {"train/" + name: float(value) for name, value in zip(names, vals)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--matches", type=int, default=50_000)
    parser.add_argument("--hours", type=float, default=1.0)
    parser.add_argument("--n-envs", type=int, default=32)
    parser.add_argument("--batch-matches", type=int, default=0,
                        help="partidas por atualização PPO (0 usa n-envs)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--input-mode", choices=["full", "compact"], default="compact")
    parser.add_argument("--hand-episodes", action=argparse.BooleanOptionalAction, default=True,
                        help="episódios por mão usando tabela de equidade W atualizada dinamicamente")
    parser.add_argument("--reset-per-hand", action=argparse.BooleanOptionalAction, default=True,
                        help="reseta a LSTM em cada nova mão (inclusive redistribuições)")
    parser.add_argument("--equity-update-every", type=int, default=512,
                        help="partidas entre recálculos dinâmicos da tabela W")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--sequence-batch", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--lr-schedule", choices=["constant", "cosine"], default="constant")
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--actor-lr-scale", type=float, default=0.3,
                        help="fator de LR do ator em relação ao crítico quando há imitação/warm-start")
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--ent-coef", type=float, default=0.005)
    parser.add_argument("--ent-coef-end", type=float, default=-1.0,
                        help="valor final de ent-coef com decaimento cosseno (<0 mantém constante)")
    parser.add_argument("--belief-coef", type=float, default=0.05)
    parser.add_argument("--kl-ref-coef", type=float, default=0.05,
                        help="penalidade inicial de KL contra a política de referência pós-imitação (decai até 0)")
    parser.add_argument("--kl-ref-decay-fraction", type=float, default=0.5,
                        help="fração das partidas totais até kl-ref-coef chegar a 0")
    parser.add_argument("--centralized", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--opponent", choices=["counts", "high", "random", "tactical", "search", "mix"], default="counts")
    parser.add_argument("--teacher", choices=["counts", "tactical", "search", "pimc"], default="search")
    parser.add_argument("--workers", type=int, default=1, help="workers CPU paralelos para coleta")
    parser.add_argument("--warm-start", help="carrega pesos de um checkpoint team_recurrent para nova sessão")
    parser.add_argument("--imitation-matches", type=int, default=512)
    parser.add_argument("--imitation-epochs", type=int, default=8)
    parser.add_argument("--critic-warmup-epochs", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=2048)
    parser.add_argument("--eval-matches", type=int, default=1024)
    parser.add_argument("--test-matches", type=int, default=4096)
    parser.add_argument("--paired-eval", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tensorboard-logdir", default="runs/tensorboard/team_v2")
    parser.add_argument("--league", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--league-fraction", type=float, default=0.30,
                        help="fração de partidas contra o pool congelado quando --league está ativo")
    parser.add_argument("--initial-league", nargs="*", default=[],
                        help="checkpoints iniciais fixos adicionados ao pool da liga")
    parser.add_argument("--benchmark-checkpoint",
                        help="checkpoint congelado avaliado como régua fixa em cada marco")
    parser.add_argument("--resume")
    parser.add_argument("--warm-start-actor", help="ator recorrente SB3 compatível (requer --input-mode full)")
    args = parser.parse_args()

    if args.warm_start_actor and args.input_mode != "full":
        args.input_mode = "full"
    batch_matches = args.batch_matches if args.batch_matches > 0 else args.n_envs
    if min(args.n_envs, batch_matches, args.matches, args.sequence_batch,
           args.eval_every, args.eval_matches, args.test_matches) < 1:
        parser.error("Contagens devem ser positivas")
    if not 0 <= args.gae_lambda <= 1 or args.hours <= 0:
        parser.error("Lambda deve estar em [0,1] e hours deve ser positivo")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "latest.pt").exists() and not args.resume:
        parser.error("Diretório já contém um treino; use --resume ou outro --output")

    config = vars(args).copy()
    config["batch_matches"] = batch_matches
    matches = timesteps = 0
    equity_estimator = MatchEquityEstimator()

    if args.resume:
        agent, checkpoint = load_team(args.resume, args.device)
        for name in ("hidden_size", "gae_lambda", "learning_rate", "centralized", "belief_coef", "ent_coef"):
            if getattr(args, name) != checkpoint["config"][name]:
                parser.error(f"Retomada exige o mesmo {name} do checkpoint")
        policy = agent.policy
        matches, timesteps = checkpoint["matches"], checkpoint["timesteps"]
        if checkpoint.get("equity_state"):
            equity_estimator.load_state_dict(checkpoint["equity_state"])
    elif args.warm_start:
        agent, checkpoint = load_team(args.warm_start, args.device)
        policy = agent.policy
        args.input_mode = policy.input_mode
        args.hidden_size = policy.hidden_size
        config["input_mode"] = policy.input_mode
        config["hidden_size"] = policy.hidden_size
        if checkpoint.get("equity_state"):
            equity_estimator.load_state_dict(checkpoint["equity_state"])
    else:
        policy = TeamPolicy(args.hidden_size, input_mode=args.input_mode).to(args.device)
        if args.warm_start_actor:
            transfer_recurrent_actor(policy, args.warm_start_actor, args.device)

    has_warm = bool(args.warm_start_actor or args.warm_start or args.imitation_matches > 0)
    optimizer = build_optimizer(policy, args.learning_rate, args.actor_lr_scale if has_warm else 1.0)
    if args.resume and checkpoint.get("optimizer") is not None:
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
    ref_policy: TeamPolicy | None = None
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

    def emit(event, **values):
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

    def save(name):
        save_team(
            policy, out / name, config=config, optimizer=optimizer,
            matches=matches, timesteps=timesteps,
            equity_state=equity_estimator.state_dict(),
        )

    def evaluate_current(final: bool = False):
        nonlocal best
        from .team_evaluate import evaluate_team
        agent = TeamAgent(policy, args.device, reset_per_hand=(args.reset_per_hand or args.hand_episodes))
        result = evaluate_team(
            agent,
            matches=args.test_matches if final else args.eval_matches,
            seed=9_000_000 if final else 8_000_000,
            n_envs=args.n_envs,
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
                if "p_value" in m:
                    writer.add_scalar(f"evaluation/duo_vs_{opp}/p_value", m["p_value"], matches)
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
            initializer=_ppo_worker_init,
            initargs=(args.hidden_size, policy.input_mode),
        )

    def run_collect(size: int, seed_start: int, opp: str, teacher=None, use_league=None):
        if executor is None or size < args.workers:
            return collect(
                policy,
                matches=size,
                seed_start=seed_start,
                device=args.device,
                opponent=opp,
                centralized=args.centralized,
                teacher=teacher,
                league=use_league,
                league_fraction=args.league_fraction,
                league_cache=league_cache,
                hand_episodes=args.hand_episodes,
                reset_per_hand=args.reset_per_hand,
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
            tasks.append((
                cpu_state, eq_table, chunk, seed_start + cursor, opp, args.centralized,
                teacher, use_league, args.league_fraction, args.hand_episodes, args.reset_per_hand,
            ))
            cursor += chunk
        all_eps, all_outcomes = [], []
        for eps_c, outs_c, recs_c in executor.map(_ppo_worker_collect, tasks):
            all_eps.extend(eps_c)
            all_outcomes.extend(outs_c)
            for before_snap, res, tm, won in recs_c:
                equity_estimator.observe_hand(before_snap, res, tm, match_won=won)
        return all_eps, all_outcomes

    try:
        emit("started", device=args.device, centralized=args.centralized,
             hand_episodes=args.hand_episodes, input_mode=policy.input_mode, workers=args.workers)
        if args.imitation_matches and not args.resume and not args.warm_start:
            demonstrations = []
            for offset in range(0, args.imitation_matches, args.n_envs):
                if stopped:
                    break
                examples, _ = run_collect(
                    min(args.n_envs, args.imitation_matches - offset),
                    seed_start=20_000_000 + args.seed * 100_000 + offset,
                    opp="counts",
                    teacher=args.teacher,
                )
                demonstrations.extend(examples)
                emit("collection", collected_matches=min(offset + args.n_envs, args.imitation_matches))
            if demonstrations:
                im_opt = build_optimizer(policy, max(args.learning_rate, 1e-3), actor_lr_scale=1.0)
                epoch_count = args.epochs
                args.epochs = 1
                for epoch in range(0 if args.warm_start_actor else args.imitation_epochs):
                    if stopped:
                        break
                    stats = update(policy, im_opt, demonstrations, args, rng, supervised=True)
                    emit("imitation", epoch=epoch + 1, **stats)
                # Aquece apenas o crítico centralizado antes de liberar atualizações de PPO no ator.
                for c_ep in range(args.critic_warmup_epochs):
                    if stopped:
                        break
                    c_stats = update(policy, im_opt, demonstrations, args, rng, critic_only=True)
                    emit("critic_warmup", epoch=c_ep + 1, **c_stats)
                args.epochs = epoch_count
                optimizer = build_optimizer(policy, args.learning_rate, args.actor_lr_scale)
                save("imitation")
        if has_warm and args.kl_ref_coef > 0.0:
            ref_policy = copy.deepcopy(policy).to(args.device).eval()
            for p in ref_policy.parameters():
                p.requires_grad_(False)

        save("latest")
        if args.league:
            save("pool/step_000000000")
            league = list(dict.fromkeys([*initial_league_anchors, str((out / "pool" / "step_000000000").resolve())]))
        if not stopped:
            evaluate_current()

        base_ent_coef = args.ent_coef
        base_actor_lr = args.learning_rate * (args.actor_lr_scale if has_warm else 1.0)
        base_critic_lr = args.learning_rate
        next_eval = matches + args.eval_every
        next_equity_update = matches + args.equity_update_every
        while not stopped and matches < args.matches and time.perf_counter() - started < args.hours * 3600:
            prog = min(1.0, matches / max(1, args.matches))
            cos_mult = 0.5 * (1.0 + math.cos(math.pi * prog))
            if args.lr_schedule == "cosine":
                lr_scale = args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cos_mult
                optimizer.param_groups[0]["lr"] = base_actor_lr * lr_scale
                optimizer.param_groups[1]["lr"] = base_critic_lr * lr_scale
            if args.ent_coef_end >= 0.0:
                args.ent_coef = args.ent_coef_end + (base_ent_coef - args.ent_coef_end) * cos_mult
            size = min(batch_matches, args.matches - matches)
            episodes, outcomes = run_collect(
                size,
                seed_start=args.seed * 1_000_000 + matches,
                opp=args.opponent,
                use_league=league if args.league else None,
            )
            # Decaimento linear da âncora de KL para permitir superar o professor.
            kl_w = 0.0
            if ref_policy is not None and args.kl_ref_coef > 0.0:
                decay_horizon = max(1.0, args.matches * args.kl_ref_decay_fraction)
                frac = max(0.0, 1.0 - matches / decay_horizon)
                kl_w = args.kl_ref_coef * frac

            stats = update(policy, optimizer, episodes, args, rng,
                           ref_policy=ref_policy, kl_ref_weight=kl_w)
            matches += len(outcomes)
            timesteps += sum(len(e["rows"]) for e in episodes)
            elapsed = time.perf_counter() - started
            total_rows = max(1, sum(len(e["rows"]) for e in episodes))
            forced = sum(row[0][-N_ACTIONS:].sum() == 1 for e in episodes for row in e["rows"])

            eq_metrics = {}
            if args.hand_episodes and matches >= next_equity_update:
                eq_metrics = equity_estimator.recompute()
                next_equity_update = matches + args.equity_update_every

            emit(
                "progress",
                matches_per_second=(matches - initial_matches) / elapsed,
                recent_win_rate=float(np.mean([o["win"] for o in outcomes])),
                forced_action_fraction=float(forced / total_rows),
                kl_ref_weight=float(kl_w),
                current_actor_lr=float(optimizer.param_groups[0]["lr"]),
                current_ent_coef=float(args.ent_coef),
                episodes_in_batch=len(episodes),
                **stats,
                **eq_metrics,
            )
            if matches >= next_eval:
                save("latest")
                evaluate_current()
                if args.league:
                    save(f"pool/step_{matches:09d}")
                    paths = sorted((out / "pool").glob("*.pt"))
                    selected = paths[:2] + paths[-8:]
                    league = list(dict.fromkeys([*initial_league_anchors, *(str(p.with_suffix("")) for p in selected)]))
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
