"""Destilação estilo AlphaZero de `NeuralPIMCPlayer` para uma rede `TeamPolicy` maior.

Coleta trajetórias por mão geradas por um professor neural amplificado por busca PIMC
nos finais (`NeuralPIMCPlayer`), preservando alvos suaves (distribuição do professor
fora da busca + distribuição Boltzmann sobre os scores PIMC nos finais), treina ator,
cabeça de crença e crítico centralizado em uma rede maior (ex.: `hidden_size=256`), e
salva um checkpoint `team_recurrent` pronto para `--warm-start` no `team_train.py`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import math
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from .bots import ModelPlayer, baseline_action

_BASELINE_NAMES = frozenset({"counts", "high", "random", "tactical", "search", "pimc"})
from .game import Game, N_ACTIONS
from .match_equity import EQUITY_TABLE_6, MatchEquityEstimator, hand_equity_reward, score_snapshot
from .observation import observe
from .pimc import NeuralPIMCPlayer
from .policies import load_model
from .tactics import belief_targets, privileged_state, public_features
from .team_evaluate import evaluate_team
from .team_policy import TeamAgent, TeamPolicy, load_team, save_team


_WORKER_TEACHER: NeuralPIMCPlayer | None = None
_WORKER_EQ_TABLE: np.ndarray | None = None
_WORKER_OPPONENTS: dict[str, ModelPlayer] = {}


def _distill_worker_init(
    teacher_path: str,
    device: str,
    samples: int,
    mode: str,
    max_hand_tiles: int,
    max_total_tiles: int,
    skip_confident: float,
    prior_weight: float,
    opponent_specs: list[str],
):
    global _WORKER_TEACHER, _WORKER_EQ_TABLE, _WORKER_OPPONENTS
    torch.set_num_threads(1)
    agent, ckpt = load_team(teacher_path, device=device)
    eq_table = EQUITY_TABLE_6.copy()
    if ckpt.get("equity_state") and "table" in ckpt["equity_state"]:
        eq_table = np.asarray(ckpt["equity_state"]["table"], dtype=np.float64)
    _WORKER_EQ_TABLE = eq_table
    _WORKER_TEACHER = NeuralPIMCPlayer(
        agent,
        equity_table=eq_table,
        samples=samples,
        mode=mode,
        max_hand_tiles=max_hand_tiles,
        max_total_tiles=max_total_tiles,
        skip_confident=skip_confident,
        prior_weight=prior_weight,
    )
    _WORKER_OPPONENTS = {}
    for spec in opponent_specs:
        if spec not in _BASELINE_NAMES and spec not in _WORKER_OPPONENTS:
            _WORKER_OPPONENTS[spec] = ModelPlayer(spec, device="cpu")


def _play_opponent_move(
    spec: str,
    obs: np.ndarray,
    seat: int,
    rnd: int,
    rng: np.random.Generator,
    opp_cache: dict[str, ModelPlayer],
    opp_states: dict[int, tuple],
    opp_rounds: dict[int, int],
) -> int:
    if spec in _BASELINE_NAMES:
        return baseline_action(obs, spec, rng)
    if spec not in opp_cache:
        opp_cache[spec] = ModelPlayer(spec, device="cpu")
    player = opp_cache[spec]
    rph = getattr(player.model, "reset_per_hand", False)
    if seat not in opp_states or (rph and opp_rounds.get(seat) != rnd):
        opp_states.pop(seat, None)
    opp_rounds[seat] = rnd
    local = {seat: opp_states[seat]} if seat in opp_states else {}
    player.states = local
    act = player.act(obs, seat, deterministic=False)
    if seat in local:
        opp_states[seat] = local[seat]
    return act


def collect_distill_episodes(
    teacher: NeuralPIMCPlayer,
    *,
    matches: int,
    seed_start: int,
    opponent_specs: list[str],
    equity_table: np.ndarray,
    search_temp: float = 0.015,
    opp_cache: dict[str, ModelPlayer] | None = None,
) -> tuple[list[dict], dict]:
    """Coleta episódios por mão usando `teacher` contra uma mistura de adversários."""
    if opp_cache is None:
        opp_cache = {}
    episodes: list[dict] = []
    wins = 0
    per_opp: dict[str, list[int]] = {s: [0, 0] for s in opponent_specs}
    search_steps = 0
    search_overrides = 0
    real_choices = 0

    for i in range(matches):
        seed = seed_start + i
        team = seed % 2
        opp_spec = opponent_specs[i % len(opponent_specs)]
        rng = np.random.default_rng(seed + 10**9)
        game = Game(seed)
        teacher.reset()
        opp_states: dict[int, tuple] = {}
        opp_rounds: dict[int, int] = {}

        active_traj = {s: [] for s in range(4) if s % 2 == team}
        hand_start_snap = score_snapshot(game)
        hand_start_round = game.round_number
        hand_start_res_len = len(game.results)

        def flush_hand():
            nonlocal hand_start_snap, hand_start_round, hand_start_res_len
            after_snap = score_snapshot(game)
            if len(game.results) > hand_start_res_len:
                reward = hand_equity_reward(hand_start_snap, after_snap, team, table=equity_table)
            else:
                reward = 0.0
            for seat_id, rows in active_traj.items():
                if rows:
                    episodes.append({
                        "rows": rows,
                        "result": float(reward),
                        "seed": seed,
                        "seat": seat_id,
                        "round": hand_start_round,
                    })
                    active_traj[seat_id] = []
            hand_start_snap = after_snap
            hand_start_round = game.round_number
            hand_start_res_len = len(game.results)

        while not game.finished:
            seat = game.actor
            obs = observe(game, seat)
            if seat % 2 == team:
                summary, candidates = public_features(obs)
                private = privileged_state(game, seat)
                belief = belief_targets(game, seat)
                legal_count = int((obs[-N_ACTIONS:] > 0.5).sum())
                prev_ov = teacher.search_overrides
                action, target_probs, used_search = teacher.act_with_policy(
                    obs, seat, game.round_number, search_temp=search_temp
                )
                if legal_count > 1:
                    real_choices += 1
                    if used_search:
                        search_steps += 1
                        if teacher.search_overrides > prev_ov:
                            search_overrides += 1
                active_traj[seat].append((
                    obs.astype(np.float32),
                    summary.astype(np.float32),
                    candidates.astype(np.float32),
                    private.astype(np.float32),
                    target_probs.astype(np.float32),
                    belief.astype(np.float32),
                    bool(used_search),
                ))
                game.act(action)
            else:
                action = _play_opponent_move(
                    opp_spec, obs, seat, game.round_number, rng, opp_cache, opp_states, opp_rounds
                )
                game.act(action)
            if game.round_number != hand_start_round or game.finished:
                flush_hand()

        won = int(game.winner == team)
        wins += won
        per_opp[opp_spec][0] += won
        per_opp[opp_spec][1] += 1

    stats = {
        "matches": matches,
        "episodes": len(episodes),
        "win_rate": wins / max(1, matches),
        "real_choices": real_choices,
        "search_steps": search_steps,
        "search_rate": search_steps / max(1, real_choices),
        "search_overrides": search_overrides,
        "per_opponent": {k: {"wins": v[0], "matches": v[1], "win_rate": v[0] / max(1, v[1])}
                         for k, v in per_opp.items()},
    }
    return episodes, stats


def _distill_worker_run(task: tuple):
    matches, seed_start, opponent_specs, search_temp = task
    assert _WORKER_TEACHER is not None and _WORKER_EQ_TABLE is not None
    return collect_distill_episodes(
        _WORKER_TEACHER,
        matches=matches,
        seed_start=seed_start,
        opponent_specs=opponent_specs,
        equity_table=_WORKER_EQ_TABLE,
        search_temp=search_temp,
        opp_cache=_WORKER_OPPONENTS,
    )


def _collate_distill(episodes: list[dict], device: str) -> dict[str, torch.Tensor]:
    lengths = [len(e["rows"]) for e in episodes]
    maximum = max(lengths)
    n = len(episodes)
    valid = np.arange(maximum)[None, :] < np.array(lengths)[:, None]
    names = ("obs", "summary", "candidates", "private", "target_probs", "belief")
    out: dict[str, torch.Tensor] = {"valid": torch.as_tensor(valid, device=device)}
    for col, name in enumerate(names):
        sample = np.asarray(episodes[0]["rows"][0][col])
        buf = np.zeros((n, maximum, *sample.shape), dtype=np.float32)
        for i, ep in enumerate(episodes):
            buf[i, :lengths[i]] = np.asarray([r[col] for r in ep["rows"]], dtype=np.float32)
        out[name] = torch.as_tensor(buf, device=device)
    is_search = np.zeros((n, maximum), dtype=np.bool_)
    returns = np.zeros((n, maximum), dtype=np.float32)
    for i, ep in enumerate(episodes):
        is_search[i, :lengths[i]] = [bool(r[6]) for r in ep["rows"]]
        returns[i, :lengths[i]] = float(ep["result"])
    out["is_search"] = torch.as_tensor(is_search, device=device)
    out["returns"] = torch.as_tensor(returns, device=device)
    return out


def distill_epoch(
    policy: TeamPolicy,
    episodes: list[dict],
    *,
    device: str,
    sequence_batch: int,
    rng: np.random.Generator,
    optimizer: torch.optim.Optimizer | None = None,
    search_weight: float = 2.5,
    belief_coef: float = 0.05,
    critic_only: bool = False,
) -> dict[str, float]:
    training = optimizer is not None
    policy.train(training)
    order = rng.permutation(len(episodes)) if training else np.arange(len(episodes))

    tot_actor = tot_kl = tot_val = tot_bel = 0.0
    tot_choice_w = tot_choices = tot_top1 = 0.0
    tot_search = tot_search_top1 = 0.0
    tot_valid = 0.0
    y_all, yp_all = [], []

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for start in range(0, len(order), sequence_batch):
            batch_eps = [episodes[int(i)] for i in order[start:start + sequence_batch]]
            data = _collate_distill(batch_eps, device)
            valid = data["valid"]
            choices = valid & (data["obs"][..., -N_ACTIONS:].sum(-1) > 1)
            search_mask = choices & data["is_search"]

            logits, belief_logits, _ = policy.forward_actor(data["obs"], data["summary"], data["candidates"])
            log_probs = logits.log_softmax(-1)
            target_p = data["target_probs"]
            ce = -(target_p * log_probs).sum(-1)
            weights = torch.where(data["is_search"], float(search_weight), 1.0) * choices.float()
            w_sum = weights.sum()
            actor_loss = (ce * weights).sum() / w_sum.clamp_min(1.0) if w_sum > 0 else logits.sum() * 0.0

            values = policy.values(data["obs"], data["summary"], data["private"])
            value_loss = ((values - data["returns"]) ** 2)[valid].mean()
            belief_loss = F.binary_cross_entropy_with_logits(belief_logits[valid], data["belief"][valid])

            if training:
                loss = 0.5 * value_loss if critic_only else (actor_loss + 0.5 * value_loss + belief_coef * belief_loss)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Perda não finita na destilação")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()

            with torch.no_grad():
                n_val = float(valid.sum().item())
                n_ch = float(choices.sum().item())
                tot_valid += n_val
                tot_choices += n_ch
                tot_choice_w += float(w_sum.item())
                tot_actor += float((ce * weights).sum().item())
                t_ent = -(target_p * target_p.clamp_min(1e-8).log()).sum(-1)
                tot_kl += float(((ce - t_ent) * choices.float()).sum().item())
                tot_val += float(((values - data["returns"]) ** 2)[valid].sum().item())
                tot_bel += float(belief_loss.item()) * n_val
                if n_ch > 0:
                    pred = logits.argmax(dim=-1)
                    targ = target_p.argmax(dim=-1)
                    hit = (pred == targ)
                    tot_top1 += float(hit[choices].float().sum().item())
                    if search_mask.any():
                        tot_search += float(search_mask.sum().item())
                        tot_search_top1 += float(hit[search_mask].float().sum().item())
                y_all.append(data["returns"][valid].detach().cpu())
                yp_all.append(values[valid].detach().cpu())

    y_cat = torch.cat(y_all) if y_all else torch.zeros(1)
    yp_cat = torch.cat(yp_all) if yp_all else torch.zeros(1)
    var_y = y_cat.var(unbiased=False)
    ev = float(1.0 - (y_cat - yp_cat).var(unbiased=False) / var_y) if var_y > 1e-8 else 0.0
    return {
        "actor_loss": tot_actor / max(1.0, tot_choice_w),
        "kl_div": tot_kl / max(1.0, tot_choices),
        "top1_acc": tot_top1 / max(1.0, tot_choices),
        "search_top1_acc": tot_search_top1 / max(1.0, tot_search),
        "value_loss": tot_val / max(1.0, tot_valid),
        "belief_bce": tot_bel / max(1.0, tot_valid),
        "explained_variance": ev,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--matches", type=int, default=3072)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--mode", choices=["neural_endgame", "counts_endgame", "critic_1ply"], default="neural_endgame")
    parser.add_argument("--max-hand-tiles", type=int, default=4)
    parser.add_argument("--max-total-tiles", type=int, default=14)
    parser.add_argument("--skip-confident", type=float, default=0.95)
    parser.add_argument("--prior-weight", type=float, default=0.04)
    parser.add_argument("--search-temp", type=float, default=0.015)
    parser.add_argument("--search-weight", type=float, default=2.5)
    parser.add_argument("--opponents", nargs="+", default=["counts", "tactical"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--collect-device", default="cuda")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--critic-warmup-epochs", type=int, default=4)
    parser.add_argument("--sequence-batch", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--belief-coef", type=float, default=0.05)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset", help="opcional: carrega dataset já coletado (.pt)")
    parser.add_argument("--save-dataset", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-matches", type=int, default=2048)
    parser.add_argument("--tensorboard-logdir", default="runs/tensorboard/distill_256")
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(Path(args.tensorboard_logdir) / out.name), flush_secs=5)
    started = time.perf_counter()

    def emit(event: str, **vals):
        payload = {"event": event, "elapsed_seconds": time.perf_counter() - started, **vals}
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(payload) + "\n")
        print(json.dumps(payload), flush=True)

    teacher_agent, teacher_ckpt = load_team(args.teacher_checkpoint, device="cpu")
    teacher_eq_state = teacher_ckpt.get("equity_state")
    eq_table = (
        np.asarray(teacher_eq_state["table"], dtype=np.float64)
        if teacher_eq_state and "table" in teacher_eq_state
        else EQUITY_TABLE_6.copy()
    )
    del teacher_agent

    # 1. Coleta (ou carga) de demonstrações NeuralPIMC.
    if args.dataset:
        saved = torch.load(args.dataset, map_location="cpu", weights_only=False)
        episodes = saved["episodes"]
        col_stats = dict(saved.get("stats", {}))
        col_stats.setdefault("episodes", len(episodes))
        emit("dataset_loaded", path=args.dataset, **col_stats)
    else:
        t0 = time.perf_counter()
        seed_base = 30_000_000 + args.seed * 100_000
        if args.workers > 1:
            w = min(args.workers, args.matches)
            base_c, rem = divmod(args.matches, w)
            tasks = []
            cur = 0
            for idx in range(w):
                chunk = base_c + (1 if idx < rem else 0)
                tasks.append((chunk, seed_base + cur, args.opponents, args.search_temp))
                cur += chunk
            episodes = []
            tot_wins = tot_m = tot_ch = tot_s = tot_ov = 0
            per_opp_agg: dict[str, list[int]] = {s: [0, 0] for s in args.opponents}
            with ProcessPoolExecutor(
                max_workers=w,
                mp_context=mp.get_context("spawn"),
                initializer=_distill_worker_init,
                initargs=(
                    args.teacher_checkpoint, args.collect_device, args.samples, args.mode,
                    args.max_hand_tiles, args.max_total_tiles, args.skip_confident,
                    args.prior_weight, args.opponents,
                ),
            ) as ex:
                for eps_c, st_c in ex.map(_distill_worker_run, tasks):
                    episodes.extend(eps_c)
                    tot_m += st_c["matches"]
                    tot_wins += int(round(st_c["win_rate"] * st_c["matches"]))
                    tot_ch += st_c["real_choices"]
                    tot_s += st_c["search_steps"]
                    tot_ov += st_c["search_overrides"]
                    for k, v in st_c["per_opponent"].items():
                        per_opp_agg[k][0] += v["wins"]
                        per_opp_agg[k][1] += v["matches"]
            col_stats = {
                "matches": tot_m,
                "episodes": len(episodes),
                "win_rate": tot_wins / max(1, tot_m),
                "real_choices": tot_ch,
                "search_steps": tot_s,
                "search_rate": tot_s / max(1, tot_ch),
                "search_override_rate": tot_ov / max(1, tot_s),
                "collect_seconds": time.perf_counter() - t0,
                "matches_per_second": tot_m / max(1e-6, time.perf_counter() - t0),
                "per_opponent": {k: {"wins": v[0], "matches": v[1], "win_rate": v[0] / max(1, v[1])}
                                 for k, v in per_opp_agg.items()},
            }
        else:
            agent, _ = load_team(args.teacher_checkpoint, device=args.collect_device)
            teacher = NeuralPIMCPlayer(
                agent,
                equity_table=eq_table,
                samples=args.samples,
                mode=args.mode,
                max_hand_tiles=args.max_hand_tiles,
                max_total_tiles=args.max_total_tiles,
                skip_confident=args.skip_confident,
                prior_weight=args.prior_weight,
            )
            episodes, col_stats = collect_distill_episodes(
                teacher,
                matches=args.matches,
                seed_start=seed_base,
                opponent_specs=args.opponents,
                equity_table=eq_table,
                search_temp=args.search_temp,
            )
            col_stats["collect_seconds"] = time.perf_counter() - t0
            col_stats["matches_per_second"] = args.matches / max(1e-6, time.perf_counter() - t0)
            col_stats["search_override_rate"] = col_stats["search_overrides"] / max(1, col_stats["search_steps"])
        emit("collected", **col_stats)
        if args.save_dataset:
            torch.save({"episodes": episodes, "stats": col_stats, "config": vars(args)}, out / "distill_dataset.pt")

    # 2. Split treino/validação estritamente por seed de partida (sem vazamento entre mãos).
    unique_seeds = sorted({e["seed"] for e in episodes})
    perm_seeds = rng.permutation(unique_seeds)
    n_val_seeds = max(1, int(round(len(unique_seeds) * args.val_fraction)))
    val_seeds = set(int(s) for s in perm_seeds[:n_val_seeds])
    train_eps = [e for e in episodes if e["seed"] not in val_seeds]
    val_eps = [e for e in episodes if e["seed"] in val_seeds]
    emit("split", train_episodes=len(train_eps), val_episodes=len(val_eps),
         train_matches=len(unique_seeds) - len(val_seeds), val_matches=len(val_seeds))

    # 3. Treinamento supervisionado da rede TeamPolicy(hidden_size=256, input_mode="compact").
    policy = TeamPolicy(args.hidden_size, input_mode="compact").to(args.device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    best_val_loss = float("inf")
    best_state = None
    for epoch in range(1, args.epochs + 1):
        prog = (epoch - 1) / max(1, args.epochs - 1) if args.epochs > 1 else 1.0
        cos_mult = 0.5 * (1.0 + math.cos(math.pi * prog))
        cur_lr = args.min_lr + (args.learning_rate - args.min_lr) * cos_mult
        for g in optimizer.param_groups:
            g["lr"] = cur_lr
        tr = distill_epoch(
            policy, train_eps, device=args.device, sequence_batch=args.sequence_batch, rng=rng,
            optimizer=optimizer, search_weight=args.search_weight, belief_coef=args.belief_coef,
        )
        va = distill_epoch(
            policy, val_eps, device=args.device, sequence_batch=args.sequence_batch, rng=rng,
            optimizer=None, search_weight=args.search_weight, belief_coef=args.belief_coef,
        )
        emit("distill_epoch", epoch=epoch, lr=cur_lr,
             **{f"train/{k}": v for k, v in tr.items()},
             **{f"val/{k}": v for k, v in va.items()})
        for k, v in tr.items():
            writer.add_scalar(f"distill_train/{k}", v, epoch)
        for k, v in va.items():
            writer.add_scalar(f"distill_val/{k}", v, epoch)
        writer.flush()
        if va["actor_loss"] < best_val_loss:
            best_val_loss = va["actor_loss"]
            best_state = copy.deepcopy(policy.state_dict())

    if best_state is not None:
        policy.load_state_dict(best_state)

    # 4. Aquecimento final apenas do crítico centralizado para EV alta antes do PPO.
    critic_opt = torch.optim.AdamW(policy.critic.parameters(), lr=args.learning_rate * 0.3, weight_decay=args.weight_decay)
    for c_ep in range(1, args.critic_warmup_epochs + 1):
        tr_c = distill_epoch(
            policy, train_eps, device=args.device, sequence_batch=args.sequence_batch, rng=rng,
            optimizer=critic_opt, critic_only=True,
        )
        va_c = distill_epoch(
            policy, val_eps, device=args.device, sequence_batch=args.sequence_batch, rng=rng,
            optimizer=None, critic_only=True,
        )
        emit("critic_warmup", epoch=c_ep,
             train_value_loss=tr_c["value_loss"], train_ev=tr_c["explained_variance"],
             val_value_loss=va_c["value_loss"], val_ev=va_c["explained_variance"])

    cfg = {
        "hidden_size": args.hidden_size,
        "input_mode": "compact",
        "hand_episodes": True,
        "reset_per_hand": True,
        "distilled_from": args.teacher_checkpoint,
        "distill_matches": args.matches,
        "distill_samples": args.samples,
    }
    save_team(policy, out / "best", config=cfg, equity_state=teacher_eq_state,
              extra={"best_val_actor_loss": best_val_loss})
    save_team(policy, out / "latest", config=cfg, equity_state=teacher_eq_state,
              extra={"best_val_actor_loss": best_val_loss})

    # 5. Avaliação pareada imediata vs counts, tactical e teacher (PPO_500k).
    if args.eval_matches > 0:
        b_model, b_alg = load_model(args.teacher_checkpoint, args.device)
        student_agent = TeamAgent(policy, args.device, reset_per_hand=True)
        eval_res = evaluate_team(
            student_agent,
            matches=args.eval_matches,
            seed=9_000_000,
            n_envs=32,
            benchmark=("teacher", b_model, b_alg),
            paired=True,
            include_outcomes=False,
        )
        (out / "distill_eval.json").write_text(json.dumps(eval_res, indent=2))
        emit("distill_eval", **eval_res)
    writer.close()


if __name__ == "__main__":
    main()
