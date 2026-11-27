"""Demonstrações públicas, clonagem recorrente e aquecimento separado do crítico."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import time

import numpy as np
import torch

from .bots import baseline_choices
from .evaluate import evaluate
from .game import Game, N_ACTIONS
from .observation import OBS_SIZE, observe
from .policies import build_model, load_model, save_model, warm_start
from .vector import make_vector


def demonstration(seed, teacher="counts"):
    """Quatro sequências privadas por partida; rótulos dependem só da observação."""
    game = Game(seed)
    rng = np.random.default_rng(seed)
    observations, targets = [[] for _ in range(4)], [[] for _ in range(4)]
    while not game.finished:
        seat = game.actor
        obs = observe(game, seat)
        choices = baseline_choices(obs, teacher)
        target = np.zeros(N_ACTIONS, dtype=bool)
        target[choices] = True
        observations[seat].append(obs.astype(np.float16))
        targets[seat].append(target)
        game.act(int(rng.choice(choices)))
    return [(np.asarray(observations[s]), np.asarray(targets[s]),
             float(1 if s % 2 == game.winner else -1), seed, s)
            for s in range(4) if observations[s]]


def collect_shard(path, seeds, teacher="counts"):
    episodes = [episode for seed in seeds for episode in demonstration(seed, teacher)]
    lengths = np.array([len(e[0]) for e in episodes], dtype=np.int64)
    observations = np.concatenate([e[0] for e in episodes])
    targets = np.concatenate([e[1] for e in episodes])
    np.savez_compressed(path, observations=observations, targets=targets,
                        offsets=np.r_[0, lengths.cumsum()],
                        returns=np.array([e[2] for e in episodes], dtype=np.float32),
                        game_seeds=np.array([e[3] for e in episodes], dtype=np.int64),
                        seats=np.array([e[4] for e in episodes], dtype=np.int8))
    return {"path": str(path), "matches": len(seeds), "sequences": len(episodes),
            "observations": len(observations),
            "choices": int((observations[:, -N_ACTIONS:].sum(1) > 1).sum())}


def collect_dataset(root, *, train_matches, validation_matches, test_matches,
                    seed=42, workers=8, shard_matches=100, emit=None, teacher="counts"):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    config = dict(train_matches=train_matches, validation_matches=validation_matches,
                  test_matches=test_matches, seed=seed, shard_matches=shard_matches,
                  observation_version=1, teacher=teacher, format_version=1, engine_rng_version=2)
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["config"] != config:
            raise ValueError("Dataset existente tem outra configuração; escolha outro diretório")
        if not all(Path(s["path"]).exists() for shards in manifest["splits"].values() for s in shards):
            raise ValueError("Dataset incompleto")
        return manifest
    if max(train_matches, validation_matches, test_matches) >= 10_000_000:
        raise ValueError("As faixas de sementes dos splits não podem se sobrepor")
    tasks = []
    for offset, (split, count) in enumerate((("train", train_matches),
                                           ("validation", validation_matches), ("test", test_matches))):
        folder = root / split
        folder.mkdir(exist_ok=True)
        for start in range(0, count, shard_matches):
            seeds = list(range(seed + offset * 10_000_000 + start,
                               seed + offset * 10_000_000 + min(start + shard_matches, count)))
            tasks.append((split, folder / f"shard_{start:07d}.npz", seeds))
    manifest = {"config": config, "splits": {name: [] for name in ("train", "validation", "test")}}
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        pending = {pool.submit(collect_shard, path.resolve(), seeds, teacher): split
                   for split, path, seeds in tasks}
        completed = 0
        for future in as_completed(pending):
            result = future.result()
            split = pending[future]
            manifest["splits"][split].append(result)
            completed += result["matches"]
            if emit:
                emit("collection", split=split, collected_matches=completed,
                     total_matches=train_matches + validation_matches + test_matches)
    for shards in manifest["splits"].values():
        shards.sort(key=lambda s: s["path"])
    temporary = manifest_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2))
    os.replace(temporary, manifest_path)
    return manifest


def load_sequences(manifest, split):
    episodes = []
    for shard in manifest["splits"][split]:
        with np.load(shard["path"]) as data:
            obs, targets = data["observations"], data["targets"]
            offsets, returns = data["offsets"], data["returns"]
            for index, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
                episodes.append((obs[start:end], targets[start:end], float(returns[index])))
    return episodes


def sequence_batch(episodes, device):
    lengths = np.array([len(e[0]) for e in episodes])
    shape = (len(episodes), int(lengths.max()))
    observations = np.zeros((*shape, OBS_SIZE), dtype=np.float32)
    targets = np.zeros((*shape, N_ACTIONS), dtype=bool)
    returns = np.zeros(shape, dtype=np.float32)
    valid = np.arange(shape[1])[None, :] < lengths[:, None]
    for i, (obs, target, value) in enumerate(episodes):
        observations[i, :len(obs)] = obs
        targets[i, :len(obs)] = target
        returns[i, :len(obs)] = value
    return tuple(torch.as_tensor(x, device=device) for x in (observations, targets, valid, returns))


def sequence_actor_logits(policy, observations):
    """Preserva todos os turnos e reinicia a LSTM apenas entre partidas/assentos."""
    batch, steps, width = observations.shape
    features = policy.pi_features_extractor(observations.reshape(-1, width))
    output, _ = policy.lstm_actor(features.reshape(batch, steps, -1).transpose(0, 1))
    latent = policy.mlp_extractor.forward_actor(output.transpose(0, 1).reshape(batch * steps, -1))
    logits = policy.action_net(latent).reshape(batch, steps, N_ACTIONS)
    legal = observations[..., -N_ACTIONS:] > .5
    legal = legal | ~legal.any(-1, keepdim=True)  # padding finito
    return logits.masked_fill(~legal, -1e8)


def imitation_loss(logits, targets, observations, valid):
    choices = valid & (observations[..., -N_ACTIONS:].sum(-1) > 1)
    probabilities = targets.float() / targets.sum(-1, keepdim=True).clamp_min(1)
    cross_entropy = -(probabilities * logits.log_softmax(-1)).sum(-1)
    correct = targets.gather(-1, logits.argmax(-1, keepdim=True)).squeeze(-1)
    count = choices.sum()
    loss = (cross_entropy * choices).sum() / count.clamp_min(1)
    return loss, int((correct & choices).sum().item()), int(count.item())


def sequence_values(policy, observations):
    batch, steps, width = observations.shape
    features = policy.vf_features_extractor(observations.reshape(-1, width))
    output, _ = policy.lstm_critic(features.reshape(batch, steps, -1).transpose(0, 1))
    latent = policy.mlp_extractor.forward_critic(output.transpose(0, 1).reshape(batch * steps, -1))
    return policy.value_net(latent).reshape(batch, steps)


def run_epoch(model, episodes, *, batch_size=128, optimizer=None, rng=None, critic=False):
    model.policy.set_training_mode(optimizer is not None)
    indices = np.arange(len(episodes))
    if optimizer is not None:
        rng.shuffle(indices)
    loss_total, correct_total, count_total, tokens = 0., 0, 0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for start in range(0, len(indices), batch_size):
            selected = [episodes[i] for i in indices[start:start + batch_size]]
            obs, targets, valid, returns = sequence_batch(selected, model.device)
            if critic:
                values = sequence_values(model.policy, obs)
                count = int(valid.sum().item())
                loss = ((values - returns).square() * valid).sum() / max(1, count)
                correct = 0
            else:
                logits = sequence_actor_logits(model.policy, obs)
                loss, correct, count = imitation_loss(logits, targets, obs, valid)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 1.)
                optimizer.step()
            loss_total += float(loss.detach()) * count
            correct_total += correct
            count_total += count
            tokens += int(valid.sum().item())
    return {"loss": loss_total / max(1, count_total),
            "accuracy": correct_total / max(1, count_total), "choices": count_total, "tokens": tokens}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="runs/imitation_counts")
    parser.add_argument("--dataset", default="runs/demonstrations_counts")
    parser.add_argument("--teacher", choices=["counts", "tactical", "search"], default="counts")
    parser.add_argument("--warm-start", help="ator/crítico SB3 inicial; novo otimizador supervisionado")
    parser.add_argument("--train-matches", type=int, default=6000)
    parser.add_argument("--validation-matches", type=int, default=750)
    parser.add_argument("--test-matches", type=int, default=750)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shard-matches", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--critic-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128, help="sequências completas por lote")
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--eval-matches", type=int, default=2048)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--tensorboard-logdir", default="runs/tensorboard")
    parser.add_argument("--tensorboard-run-name", help="nome único da execução dentro do logdir")
    args = parser.parse_args()
    if any(getattr(args, key) < 1 for key in ("train_matches", "validation_matches", "test_matches",
                                             "workers", "shard_matches", "epochs", "batch_size",
                                             "eval_matches", "eval_every")) or args.critic_epochs < 0:
        parser.error("Contagens devem ser positivas e critic-epochs >= 0")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.jsonl").exists():
        parser.error("Diretório já contém execução; escolha outro --output")
    torch.set_num_threads(2)
    rng = np.random.default_rng(args.seed)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    (out / "train.pid").write_text(str(os.getpid()))
    started = time.perf_counter()
    stopped = False
    def stop(signum, frame):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(str(Path(args.tensorboard_logdir) / (args.tensorboard_run_name or out.name)))
    def emit(event, epoch=0, **values):
        row = dict(event=event, epoch=epoch, wall_time=time.time(),
                   elapsed_seconds=round(time.perf_counter() - started, 3), **values)
        with (out / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        for key, value in values.items():
            if isinstance(value, (int, float)):
                writer.add_scalar(f"{event}/{key}", value, epoch)
        writer.flush()
        print(json.dumps(row), flush=True)
    env = None
    try:
        emit("started", phase="collection", args=vars(args))
        manifest = collect_dataset(args.dataset, train_matches=args.train_matches,
                                   validation_matches=args.validation_matches, test_matches=args.test_matches,
                                   seed=args.seed, workers=args.workers, shard_matches=args.shard_matches, emit=emit,
                                   teacher=args.teacher)
        if stopped:
            emit("finished", phase="collection", stop_reason="signal")
            return
        training = load_sequences(manifest, "train")
        validation = load_sequences(manifest, "validation")
        env = make_vector(1, backend="dummy", seed=args.seed)
        model = build_model("recurrent", env, device=args.device, seed=args.seed, hidden_size=args.hidden_size)
        if args.warm_start:
            warm_start(model, args.warm_start, "recurrent")
        # Optimizadores separados: a regressão do crítico não altera o ator.
        actor_params = [p for name, p in model.policy.named_parameters()
                        if name.startswith(("lstm_actor.", "mlp_extractor.policy_net.", "action_net."))]
        optimizer = torch.optim.Adam(actor_params, lr=args.learning_rate)
        best = float("inf")
        def checkpoint(name, epoch, **extra):
            save_model(model, out / name, "recurrent", {"matches": 0, "stage": "imitation",
                       "epoch": epoch, "args": vars(args), **extra})
        for epoch in range(1, args.epochs + 1):
            train = run_epoch(model, training, batch_size=args.batch_size, optimizer=optimizer, rng=rng)
            val = run_epoch(model, validation, batch_size=args.batch_size)
            emit("imitation", epoch, train_loss=train["loss"], train_accuracy=train["accuracy"],
                 validation_loss=val["loss"], validation_accuracy=val["accuracy"],
                 train_choices=train["choices"], validation_choices=val["choices"])
            checkpoint("latest", epoch)
            if val["loss"] < best:
                best = val["loss"]
                checkpoint("best_actor", epoch, validation=val)
            if epoch % args.eval_every == 0 or epoch == args.epochs:
                result = evaluate(model, "recurrent", matches=min(512, args.eval_matches),
                                  seed=1_000_000, deterministic=True)
                emit("validation_play", epoch, **result)
            if stopped:
                emit("finished", epoch, phase="imitation", stop_reason="signal")
                return
        model, _ = load_model(out / "best_actor", args.device, env)
        best_actor_epoch = json.loads((out / "best_actor.json").read_text())["epoch"]
        critic_params = [p for name, p in model.policy.named_parameters()
                         if name.startswith(("lstm_critic.", "mlp_extractor.value_net.", "value_net."))]
        critic_optimizer = torch.optim.Adam(critic_params, lr=args.learning_rate)
        best_critic = float("inf")
        checkpoint("best", best_actor_epoch)
        for epoch in range(1, args.critic_epochs + 1):
            train = run_epoch(model, training, batch_size=args.batch_size, optimizer=critic_optimizer,
                              rng=rng, critic=True)
            val = run_epoch(model, validation, batch_size=args.batch_size, critic=True)
            emit("critic", epoch, train_mse=train["loss"], validation_mse=val["loss"])
            if val["loss"] < best_critic:
                best_critic = val["loss"]
                checkpoint("best", best_actor_epoch, critic_epoch=epoch)
            if stopped:
                emit("finished", epoch, phase="critic", stop_reason="signal")
                return
        model, _ = load_model(out / "best", args.device, env)
        test = run_epoch(model, load_sequences(manifest, "test"), batch_size=args.batch_size)
        emit("heldout", best_actor_epoch, loss=test["loss"], accuracy=test["accuracy"], choices=test["choices"])
        for name, evaluated_model in (("teacher", None), ("student", model)):
            result = evaluate(evaluated_model, "recurrent", matches=args.eval_matches, seed=2_000_000,
                              baseline=args.teacher, deterministic=True)
            (out / f"{name}_test.json").write_text(json.dumps(result, indent=2))
            emit(f"test_{name}", best_actor_epoch, **result)
        chosen = json.loads((out / "best.json").read_text())
        checkpoint("latest", best_actor_epoch, critic_epoch=chosen.get("critic_epoch", 0))
        emit("finished", best_actor_epoch, phase="complete", stop_reason="epochs")
    finally:
        if env is not None:
            env.close()
        writer.close()


if __name__ == "__main__":
    main()
