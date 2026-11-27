"""Bateria supervisionada em dois processos: ablações SB3 e PPO em dupla.

Controles repetidos em três sementes; nenhuma seleção usa o teste independente.
O processo mantém estado/PIDs, limites de tempo e relatório atualizado em disco.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import threading
import time


def atomic_json(path, value):
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    os.replace(temporary, path)


def summarize(root):
    root = Path(root)
    rows = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or not (folder / "config.json").exists():
            continue
        config = json.loads((folder / "config.json").read_text())
        events = []
        if (folder / "metrics.jsonl").exists():
            for line in (folder / "metrics.jsonl").read_text().splitlines():
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        progress = [e for e in events if e["event"] == "progress"]
        evaluations = [e for e in events if e["event"] == "evaluation"]
        latest = events[-1] if events else {}
        row = {"run": folder.name, "seed": config["seed"], "matches": latest.get("matches", 0),
               "stage": latest.get("event"), "seconds": latest.get("elapsed_seconds", 0),
               "speed": progress[-1].get("matches_per_second") if progress else None}
        if evaluations:
            evaluation = evaluations[-1]
            row["validation"] = ({k: v["win_rate"] for k, v in evaluation["opponents"].items()}
                                 if "opponents" in evaluation else evaluation["win_rate"])
        test = folder / "independent_test.json"
        if test.exists():
            content = json.loads(test.read_text())
            row["test"] = ({k: {n: v[n] for n in ("win_rate", "win_rate_ci95")}
                            for k, v in content["opponents"].items()} if "opponents" in content else
                           {k: content[k] for k in ("win_rate", "win_rate_ci95")})
        rows.append(row)
    result = {"updated_at": time.time(), "runs": rows,
              "note": "Resultados de teste não são usados para escolher checkpoints/configurações."}
    atomic_json(root / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="runs/experiments_v2")
    parser.add_argument("--warm-start", default="runs/curriculum_counts_20261125/imitation/best")
    parser.add_argument("--hours", type=float, default=2.5)
    parser.add_argument("--sb3-matches", type=int, default=20000)
    parser.add_argument("--team-matches", type=int, default=8192)
    parser.add_argument("--eval-matches", type=int, default=512)
    parser.add_argument("--test-matches", type=int, default=2048)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--n-envs", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    subprocess.run([sys.executable, "-c", "import torch; import sb3_contrib"], check=True)
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "status.json").exists():
        parser.error("Experimento existente; escolha outro --output")
    warm = str(Path(args.warm_start).resolve())
    if not Path(warm).with_suffix(".zip").exists():
        parser.error("Ator inicial não encontrado")
    atomic_json(out / "config.json", vars(args))
    # Cada processo usa a mesma cópia de código, mesmo se o workspace mudar.
    workspace = Path.cwd()
    source = out / "source"
    shutil.copytree(workspace / "domino", source / "domino", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("README.md", "requirements.txt", "pyproject.toml"):
        shutil.copy2(workspace / name, source / name)
    atomic_json(out / "source_manifest.json", {"python": sys.executable, "files": {
        str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in source.rglob("*") if p.is_file()}})
    tensorboard_root = workspace / "runs" / "tensorboard" / out.name
    started = time.perf_counter()
    stopped = threading.Event()
    lock = threading.Lock()
    active, complete, failures = {}, [], []
    children = {}

    def write_status():
        atomic_json(out / "status.json", {"phase": "running" if not stopped.is_set() else "stopping",
            "pid": os.getpid(), "active": active.copy(), "completed": list(complete),
            "failed": list(failures), "elapsed_seconds": time.perf_counter() - started})

    def stop(*_):
        stopped.set()
        # O laço principal envia sinais; o handler não adquire locks.
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    (out / "supervisor.pid").write_text(str(os.getpid()))

    def execute(name, command):
        if stopped.is_set() or time.perf_counter() - started > args.hours * 3600:
            return False
        with (out / f"{name}.log").open("a") as log:
            process = subprocess.Popen([sys.executable, "-m", *command], cwd=source,
                                       stdout=log, stderr=subprocess.STDOUT)
            with lock:
                children[name] = process
                active[name] = {"pid": process.pid, "command": command}
                write_status()
            code = process.wait()
        with lock:
            active.pop(name, None)
            children.pop(name, None)
            (complete if code == 0 else failures).append({"name": name, "returncode": code})
            write_status()
        return code == 0 and not stopped.is_set()

    def sb3_queue():
        variants = [("all_turns_l095", .95, False), ("choices_l095", .95, True),
                    ("choices_l099", .99, True), ("choices_l100", 1., True)]
        # Mesma taxa de aprendizado nos quatro braços; isola máscara e lambda.
        for seed in args.seeds:
            for variant, lam, decision in variants:
                name = f"sb3_{variant}_s{seed}"
                folder = out / name
                command = ["domino.train", "--output", str(folder), "--warm-start", warm,
                    "--algorithm", "recurrent", "--device", args.device, "--n-envs", str(args.n_envs),
                    "--matches", str(args.sb3_matches), "--hours", ".4", "--seed", str(seed),
                    "--learning-rate", ".0001", "--gae-lambda", str(lam), "--no-selfplay",
                    "--decision-only" if decision else "--no-decision-only", "--eval-seconds", "45",
                    "--eval-matches", str(args.eval_matches), "--checkpoint-seconds", "60"]
                if not execute(name, command):
                    if stopped.is_set():
                        return
                    continue
                execute(name + "_test", ["domino.evaluate", "--checkpoint", str(folder / "latest"),
                    "--device", args.device, "--matches", str(args.test_matches), "--seed", "9000000",
                    "--output", str(folder / "independent_test.json")])

    def team_queue():
        variants = [("local", False, 0.), ("central", True, 0.), ("central_belief", True, .05)]
        for seed in args.seeds:
            for variant, central, auxiliary in variants:
                name = f"team_{variant}_s{seed}"
                command = ["domino.team_train", "--output", str(out / name),
                    "--warm-start-actor", warm, "--matches", str(args.team_matches), "--hours", ".4",
                    "--device", args.device, "--n-envs", str(args.n_envs), "--seed", str(seed),
                    "--centralized" if central else "--no-centralized", "--belief-coef", str(auxiliary),
                    "--imitation-matches", "256", "--eval-every", "2048",
                    "--tensorboard-logdir", str(tensorboard_root / "team"),
                    "--eval-matches", str(args.eval_matches), "--test-matches", str(args.test_matches)]
                if not execute(name, command) and stopped.is_set():
                    return

    bridge = subprocess.Popen([sys.executable, "-m", "domino.tensorboard", "--runs",
        *[str(out / f"sb3_{name}_s{seed}") for seed in args.seeds for name in
          ("all_turns_l095", "choices_l095", "choices_l099", "choices_l100")],
        "--logdir", str(tensorboard_root / "sb3"), "--follow"], cwd=source,
        stdout=(out / "tensorboard_bridge.log").open("w"), stderr=subprocess.STDOUT)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(sb3_queue), pool.submit(team_queue)]
            while not all(f.done() for f in futures):
                if time.perf_counter() - started > args.hours * 3600:
                    stopped.set()
                with lock:
                    if stopped.is_set():
                        for process in children.values():
                            if process.poll() is None:
                                process.terminate()
                    write_status()
                summarize(out)
                time.sleep(5)
            for future in futures:
                future.result()
        summarize(out)
        atomic_json(out / "status.json", {"phase": "stopped" if stopped.is_set() else
            "complete_with_failures" if failures else "complete", "pid": os.getpid(),
            "completed": complete, "failed": failures, "elapsed_seconds": time.perf_counter() - started})
    finally:
        stopped.set()
        with lock:
            for process in children.values():
                if process.poll() is None:
                    process.terminate()
        # Importação final antes de fechar o exportador.
        time.sleep(3)
        bridge.terminate()
        bridge.wait(timeout=30)


if __name__ == "__main__":
    main()
