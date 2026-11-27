"""Executa imitação, controle PPO e PPO inicializado por demonstrações."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="runs/curriculum_counts")
    parser.add_argument("--dataset", default="runs/demonstrations_counts")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--train-matches", type=int, default=6000)
    parser.add_argument("--validation-matches", type=int, default=750)
    parser.add_argument("--test-matches", type=int, default=750)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--critic-epochs", type=int, default=3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--eval-matches", type=int, default=2048)
    parser.add_argument("--ppo-matches", type=int, default=200000)
    parser.add_argument("--ppo-hours", type=float, default=1)
    parser.add_argument("--n-envs", type=int, default=32, help="ambientes por braço PPO")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gae-lambda", type=float, default=.95)
    parser.add_argument("--minimum-accuracy", type=float, default=.90)
    parser.add_argument("--tensorboard-logdir", default="runs/tensorboard")
    args = parser.parse_args()
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "status.json").exists():
        parser.error("Diretório já utilizado; escolha outro --output")
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    (out / "pipeline.pid").write_text(str(os.getpid()))
    children = []
    streams = []
    stopped = False
    def status(phase, **extra):
        row = dict(phase=phase, pid=os.getpid(), wall_time=time.time(), **extra)
        temporary = out / "status.tmp"
        temporary.write_text(json.dumps(row, indent=2))
        os.replace(temporary, out / "status.json")
        print(json.dumps(row), flush=True)
    def stop(signum, frame):
        nonlocal stopped
        stopped = True
        for process in children:
            if process.poll() is None:
                process.terminate()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    def launch(name, command):
        stream = (out / f"{name}.log").open("a")
        streams.append(stream)
        process = subprocess.Popen([sys.executable, "-u", "-m", *command], stdout=stream,
                                   stderr=subprocess.STDOUT)
        children.append(process)
        return process
    try:
        bc = out / "imitation"
        process = launch("imitation", ["domino.imitation", "--output", str(bc),
            "--dataset", args.dataset, "--device", args.device, "--seed", str(args.seed),
            "--train-matches", str(args.train_matches), "--validation-matches", str(args.validation_matches),
            "--test-matches", str(args.test_matches), "--epochs", str(args.epochs),
            "--critic-epochs", str(args.critic_epochs), "--workers", str(args.workers),
            "--eval-matches", str(args.eval_matches), "--tensorboard-logdir", args.tensorboard_logdir,
            "--tensorboard-run-name", out.name + "/imitation"])
        status("imitation", child_pid=process.pid)
        code = process.wait()
        if code or stopped:
            status("stopped" if stopped else "failed", stage="imitation", returncode=code)
            return
        actor = json.loads((bc / "best_actor.json").read_text())
        accuracy = actor["validation"]["accuracy"]
        if accuracy < args.minimum_accuracy:
            status("quality_gate", validation_accuracy=accuracy, required=args.minimum_accuracy,
                   detail="PPO não iniciado; ajustar imitação antes de escalar")
            return
        common = ["domino.train", "--algorithm", "recurrent", "--device", args.device,
                  "--n-envs", str(args.n_envs), "--matches", str(args.ppo_matches),
                  "--hours", str(args.ppo_hours), "--seed", str(args.seed),
                  "--no-selfplay", "--reward-mode", "terminal", "--gae-lambda", str(args.gae_lambda),
                  "--checkpoint-seconds", "120", "--eval-seconds", "120", "--eval-matches", "1024"]
        branch_paths = [out / "ppo_imitation", out / "ppo_control"]
        trained = launch("ppo_imitation", [*common, "--warm-start", str(bc / "best"),
                                         "--output", str(branch_paths[0])])
        control = launch("ppo_control", [*common, "--output", str(branch_paths[1])])
        bridge = launch("tensorboard_bridge", ["domino.tensorboard", "--runs", *map(str, branch_paths),
                         "--logdir", str(Path(args.tensorboard_logdir) / out.name), "--follow"])
        status("ppo", branches={"imitation": trained.pid, "control": control.pid},
               validation_accuracy=accuracy, matches_per_branch=args.ppo_matches)
        codes = {"imitation": trained.wait(), "control": control.wait()}
        if any(codes.values()) or stopped:
            status("stopped" if stopped else "failed", stage="ppo", returncodes=codes)
            return
        for branch in branch_paths:
            process = launch(branch.name + "_test", ["domino.evaluate", "--checkpoint", str(branch / "latest"),
                "--device", args.device, "--matches", str(args.eval_matches), "--seed", "6000000",
                "--output", str(branch / "independent_test.json")])
            if process.wait():
                status("failed", stage="final_evaluation", branch=branch.name)
                return
        status("complete", tests={p.name: str(p / "independent_test.json") for p in branch_paths})
        # Importa o último evento antes de encerrar o exportador.
        time.sleep(3)
        bridge.terminate()
        bridge.wait()
    finally:
        for process in children:
            if process.poll() is None:
                process.terminate()
        for process in children:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for stream in streams:
            stream.close()


if __name__ == "__main__":
    main()
