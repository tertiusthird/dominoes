from __future__ import annotations
import argparse
from collections import Counter, deque
import json
import os
from pathlib import Path
import signal
import time
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from .evaluate import evaluate
from .policies import build_model, load_model, save_model, warm_start
from .vector import make_vector


class SessionCallback(BaseCallback):
    def __init__(self, args, initial_matches=0):
        super().__init__()
        self.args = args
        self.out = Path(args.output)
        self.matches = initial_matches
        self.initial_matches = initial_matches
        self.hands = 0
        self.actions = 0
        self.wins = deque(maxlen=2000)
        self.kinds = Counter()
        self.started = time.perf_counter()
        self.next_save = self.started + args.checkpoint_seconds
        self.next_eval = self.started + args.eval_seconds
        self.next_report = self.started + 15
        self.stop_requested = False
        self.best = -float("inf")
        self.samples = self.forced_samples = self.nonzero_rewards = 0
        metadata = self.out / "best.json"
        if metadata.exists():
            self.best = json.loads(metadata.read_text()).get("evaluation", {}).get("win_rate", self.best)

    def emit(self, kind, **values):
        event = {"event": kind, "matches": self.matches, "timesteps": self.model.num_timesteps,
                 "elapsed_seconds": round(time.perf_counter() - self.started, 3),
                 "wall_time": time.time(), **values}
        with (self.out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(event) + "\n")
        print(json.dumps(event), flush=True)

    def checkpoint(self, name="latest"):
        save_model(self.model, self.out / name, self.args.algorithm,
                   {"matches": self.matches, "args": vars(self.args)})
        if self.args.selfplay:
            pool_dir = self.out / "pool"
            snapshot = pool_dir / f"step_{self.model.num_timesteps:012d}"
            if not snapshot.with_suffix(".zip").exists():
                save_model(self.model, snapshot, self.args.algorithm)
            # Manifesto atômico; arquivos antigos permanecem válidos para workers em execução.
            paths = sorted(pool_dir.glob("step_*.zip"))[-self.args.pool_size:]
            temp = pool_dir / "pool.tmp"
            temp.write_text(json.dumps({"checkpoints": [str(p.resolve()) for p in paths]}))
            os.replace(temp, pool_dir / "pool.json")

    def run_evaluation(self):
        result = evaluate(self.model, self.args.algorithm, matches=self.args.eval_matches,
                          n_envs=min(self.args.n_envs, 16), seed=1_000_000,
                          opponent="counts", partner="counts")
        self.emit("evaluation", eval_matches=result["matches"],
                  **{k: v for k, v in result.items() if k not in ("matches", "outcomes")})
        if result["win_rate"] > self.best:
            self.best = result["win_rate"]
            save_model(self.model, self.out / "best", self.args.algorithm,
                       {"matches": self.matches, "evaluation": result, "args": vars(self.args)})

    def _on_rollout_start(self):
        now = time.perf_counter()
        if now >= self.next_save:
            self.checkpoint()
            self.next_save = time.perf_counter() + self.args.checkpoint_seconds
        if now >= self.next_eval and now - self.started < self.args.hours * 3600:
            self.run_evaluation()
            self.next_eval = time.perf_counter() + self.args.eval_seconds

    def _on_step(self):
        previous_obs = self.model._last_obs
        if previous_obs is not None:
            legal_counts = (previous_obs[:, -self.training_env.action_space.n:] > .5).sum(axis=1)
            self.samples += len(legal_counts)
            self.forced_samples += int((legal_counts == 1).sum())
            self.nonzero_rewards += int(np.count_nonzero(self.locals["rewards"]))
        for info in self.locals["infos"]:
            if "match" in info:
                match = info["match"]
                self.matches += 1
                self.wins.append(match["win"])
                self.hands += match["hands"]
                self.actions += match["all_actions"]
                self.kinds.update(match["kinds"])
        now = time.perf_counter()
        if now >= self.next_report:
            elapsed = now - self.started
            rate = (self.matches - self.initial_matches) / elapsed
            self.emit("progress", matches_per_second=rate,
                      recent_win_rate=float(np.mean(self.wins)) if self.wins else None,
                      hands=self.hands, all_actions=self.actions,
                      forced_action_fraction=self.forced_samples / max(1, self.samples),
                      nonzero_reward_fraction=self.nonzero_rewards / max(1, self.samples),
                      projected_matches_3h=round(rate * 10800),
                      training={k: float(v) for k, v in self.model.logger.name_to_value.items()
                                if k.startswith("train/") and np.isscalar(v)})
            self.next_report = now + 15
        return not (self.stop_requested or self.matches >= self.args.matches
                    or now - self.started >= self.args.hours * 3600)

    def _on_training_end(self):
        self.checkpoint("latest")
        self.emit("finished", kinds=dict(self.kinds),
                  stop_reason="signal" if self.stop_requested else
                  "matches" if self.matches >= self.args.matches else "time_or_steps")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", choices=["ppo", "recurrent"], default="recurrent")
    parser.add_argument("--output", default="runs/recurrent")
    parser.add_argument("--matches", type=int, default=1_000_000, help="partidas completas até 6; meta total inclusive retomada")
    parser.add_argument("--hours", type=float, default=2.5, help="limite desta execução")
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--backend", choices=["dummy", "subproc"], default="subproc")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gae-lambda", type=float, default=.95)
    parser.add_argument("--decision-only", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--opponent", choices=["random", "high", "counts", "tactical"], default="counts")
    parser.add_argument("--partner", choices=["random", "high", "counts", "tactical"], default="counts")
    parser.add_argument("--reward-mode", choices=["terminal", "potential", "team_potential"], default="terminal")
    parser.add_argument("--potential-scale", type=float, default=.5)
    parser.add_argument("--lead-weight", type=float, default=.06)
    parser.add_argument("--balance-weight", type=float, default=.02)
    parser.add_argument("--checkpoint-seconds", type=float, default=120)
    parser.add_argument("--eval-seconds", type=float, default=300)
    parser.add_argument("--eval-matches", type=int, default=256)
    parser.add_argument("--selfplay", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--selfplay-fraction", type=float, default=0.5)
    parser.add_argument("--pool-size", type=int, default=8)
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--resume")
    initialization.add_argument("--warm-start", help="copiar pesos sem retomar otimizador ou contadores")
    parser.add_argument("--max-timesteps", type=int, default=10**12)
    args = parser.parse_args()
    if args.n_envs < 1 or args.matches < 1 or args.hours <= 0:
        parser.error("n-envs, matches e hours devem ser positivos")
    if not 0 <= args.gae_lambda <= 1:
        parser.error("gae-lambda deve estar em [0,1]")
    if not 0 <= args.selfplay_fraction <= 1 or args.pool_size < 1:
        parser.error("selfplay-fraction deve estar em [0,1] e pool-size >=1")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "latest.zip").exists() and not args.resume:
        parser.error("Diretório já contém treino. Use --resume ou outro --output")
    torch.set_num_threads(1)
    # Workers são criados antes de inicializar CUDA no processo de treinamento.
    env = make_vector(args.n_envs, backend=args.backend, seed=args.seed,
                      opponent=args.opponent, partner=args.partner,
                      selfplay_dir=str((output / "pool").resolve()) if args.selfplay else None,
                      selfplay_fraction=args.selfplay_fraction,
                      reward_mode=args.reward_mode, potential_scale=args.potential_scale,
                      lead_weight=args.lead_weight, balance_weight=args.balance_weight)
    initial_matches = 0
    try:
        if args.resume:
            model, algorithm = load_model(args.resume, args.device, env)
            if algorithm != args.algorithm:
                parser.error("algorithm não corresponde ao checkpoint")
            initial_matches = json.loads(Path(args.resume).with_suffix(".json").read_text()).get("matches", 0)
        else:
            model = build_model(args.algorithm, env, device=args.device, seed=args.seed,
                                n_steps=args.n_steps, batch_size=args.batch_size,
                                n_epochs=args.epochs, hidden_size=args.hidden_size,
                                learning_rate=args.learning_rate, gae_lambda=args.gae_lambda,
                                decision_only=args.decision_only)
            if args.warm_start:
                warm_start(model, args.warm_start, args.algorithm)
        if args.reward_mode != "terminal" and model.gamma != 1:
            parser.error("O potencial atual requer gamma=1")
        callback = SessionCallback(args, initial_matches)
        def stop(signum, frame):
            callback.stop_requested = True
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        (output / "config.json").write_text(json.dumps(vars(args), indent=2))
        callback.init_callback(model)
        (output / "train.pid").write_text(str(os.getpid()) + "\n")
        # Disponibiliza uma versão congelada desde a primeira partida e garante
        # checkpoint inicial mesmo se a sessão for interrompida no aquecimento.
        callback.checkpoint()
        callback.emit("started", device=str(model.device), observation_size=env.observation_space.shape,
                      cpus_available=len(os.sched_getaffinity(0)), versions={
                          "torch": torch.__version__, "cuda": torch.version.cuda})
        if initial_matches < args.matches:
            model.learn(total_timesteps=args.max_timesteps, callback=callback,
                        reset_num_timesteps=not bool(args.resume))
        else:
            callback.emit("already_complete")
    finally:
        env.close()


if __name__ == "__main__":
    main()
