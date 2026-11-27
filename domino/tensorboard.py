"""Exporta e acompanha JSONL no TensorBoard sem reiniciar ou instrumentar o treino."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import time


def event_scalars(event):
    """Mantém a avaliação de força separada do retorno contra oponentes variáveis."""
    scalars = {}
    for name in ("matches", "timesteps", "elapsed_seconds"):
        if name in event:
            scalars[f"counters/{name}"] = event[name]
    if event.get("event") == "progress":
        for source, target in {
            "matches_per_second": "speed/matches_per_second",
            "projected_matches_3h": "speed/projected_matches_3h",
            "recent_win_rate": "rollout/recent_win_rate",
            "forced_action_fraction": "rollout/forced_action_fraction",
            "nonzero_reward_fraction": "rollout/nonzero_reward_fraction",
            "hands": "counters/session_hands",
            "all_actions": "counters/session_all_actions",
        }.items():
            if source in event:
                scalars[target] = event[source]
        scalars.update(event.get("training", {}))
        if "train/entropy_loss" in scalars:
            scalars["train/entropy"] = -scalars["train/entropy_loss"]
    if event.get("event") == "evaluation":
        for name in ("win_rate", "mean_hands", "mean_decisions", "mean_all_actions", "seconds", "eval_matches"):
            if name in event:
                scalars[f"evaluation/{name}"] = event[name]
        if "win_rate_ci95" in event:
            scalars["evaluation/ci95_lower"], scalars["evaluation/ci95_upper"] = event["win_rate_ci95"]
        for seat, result in event.get("by_seat", {}).items():
            if result["matches"]:
                scalars[f"evaluation/seat_{seat}_win_rate"] = result["wins"] / result["matches"]
    if event.get("event") in ("evaluation", "finished"):
        kinds = event.get("kinds", {})
        total = sum(kinds.values())
        prefix = "evaluation" if event["event"] == "evaluation" else "rollout"
        if total:
            for name, count in kinds.items():
                scalars[f"{prefix}/hand_endings/{name}_fraction"] = count / total
    return {k: float(v) for k, v in scalars.items()
            if isinstance(v, (int, float)) and math.isfinite(v)}


class JsonlBridge:
    def __init__(self, source, destination, axis="matches"):
        from torch.utils.tensorboard import SummaryWriter

        self.source = Path(source)
        self.destination = Path(destination)
        self.destination.mkdir(parents=True, exist_ok=True)
        self.axis = axis
        self.cursor_path = self.destination / "cursor.json"
        self.state = json.loads(self.cursor_path.read_text()) if self.cursor_path.exists() else {}
        if self.state and (self.state["axis"] != axis or self.state["source"] != str(self.source.resolve())):
            raise ValueError("Destino já usado com outro arquivo/eixo; escolha outro --logdir")
        self.writer = SummaryWriter(str(self.destination), flush_secs=5)
        config = self.source.parent / "config.json"
        if config.exists():
            self.writer.add_text("configuration/arguments", "```json\n" + config.read_text() + "\n```", 0)

    def poll(self):
        if not self.source.exists():
            return 0
        stat = self.source.stat()
        identity = [stat.st_dev, stat.st_ino]
        offset = self.state.get("offset", 0)
        if self.state.get("identity") != identity or stat.st_size < offset:
            offset = 0
        processed = 0
        with self.source.open("rb") as stream:
            stream.seek(offset)
            while True:
                position = stream.tell()
                line = stream.readline()
                # Uma gravação pode estar em andamento; só consome linhas completas.
                if not line.endswith(b"\n"):
                    offset = position
                    break
                if line.strip():
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"JSON inválido em {self.source}, byte {position}") from exc
                    step = int(event[self.axis])
                    wall_time = event.get("wall_time")
                    for name, value in event_scalars(event).items():
                        self.writer.add_scalar(name, value, global_step=step, walltime=wall_time)
                    if event.get("event") == "evaluation":
                        context = {k: event[k] for k in ("opponent", "partner", "seed", "deterministic") if k in event}
                        self.writer.add_text("evaluation/context", json.dumps(context), step, walltime=wall_time)
                    processed += 1
                offset = stream.tell()
        if processed:
            self.writer.flush()
            self.state = {"source": str(self.source.resolve()), "identity": identity,
                          "offset": offset, "axis": self.axis}
            temporary = self.cursor_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(self.state))
            os.replace(temporary, self.cursor_path)
        return processed

    def close(self):
        self.writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", default=["runs/recurrent", "runs/recurrent_pilot"])
    parser.add_argument("--logdir", default="runs/tensorboard")
    parser.add_argument("--axis", choices=["matches", "timesteps"], default="matches")
    parser.add_argument("--follow", action="store_true", help="acompanha novas métricas até SIGINT/SIGTERM")
    parser.add_argument("--interval", type=float, default=2)
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("interval precisa ser positivo")
    sources = [Path(p) / "metrics.jsonl" for p in args.runs]
    names = [p.parent.name for p in sources]
    if len(set(names)) != len(names):
        parser.error("As pastas de runs precisam ter nomes distintos")
    destination = Path(args.logdir)
    destination.mkdir(parents=True, exist_ok=True)
    bridges = []
    stopped = False
    def stop(signum, frame):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    with (destination / "bridge.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Já existe um exportador ativo neste logdir")
        (destination / "bridge.pid").write_text(str(os.getpid()) + "\n")
        try:
            for source, name in zip(sources, names):
                bridges.append(JsonlBridge(source, destination / name, args.axis))
            print(json.dumps({"event": "tensorboard_bridge_started", "logdir": str(destination.resolve()),
                              "runs": args.runs, "axis": args.axis, "pid": os.getpid()}), flush=True)
            while not stopped:
                for bridge in bridges:
                    count = bridge.poll()
                    if count:
                        print(json.dumps({"run": bridge.source.parent.name, "events_imported": count}), flush=True)
                if not args.follow:
                    break
                time.sleep(args.interval)
        finally:
            for bridge in bridges:
                bridge.close()


if __name__ == "__main__":
    main()
