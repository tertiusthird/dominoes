"""Mede simulação e PPO completo; não confunde partidas, mãos e timesteps."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from .game import N_ACTIONS
from .policies import build_model
from .vector import make_vector


class CountMatches(BaseCallback):
    def __init__(self):
        super().__init__()
        self.matches = self.hands = self.actions = 0

    def _on_step(self):
        for info in self.locals["infos"]:
            if "match" in info:
                self.matches += 1
                self.hands += info["match"]["hands"]
                self.actions += info["match"]["all_actions"]
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-envs", type=int, nargs="+", default=[4, 8, 16, 32])
    parser.add_argument("--algorithms", nargs="+", choices=["ppo", "recurrent"], default=["ppo", "recurrent"])
    parser.add_argument("--backend", choices=["dummy", "subproc"], default="subproc")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--raw-seconds", type=float, default=5)
    parser.add_argument("--output", default="runs/benchmark.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = []
    for n in args.n_envs:
        env = make_vector(n, backend=args.backend, seed=17)
        try:
            obs = env.reset()
            rng = np.random.default_rng(17)
            matches = steps = 0
            start = time.perf_counter()
            while time.perf_counter() - start < args.raw_seconds:
                actions = [rng.choice(np.flatnonzero(o[-N_ACTIONS:])) for o in obs]
                obs, _, _, infos = env.step(actions)
                matches += sum("match" in info for info in infos)
                steps += n
            elapsed = time.perf_counter() - start
            raw = {"algorithm": "simulation", "n_envs": n, "matches": matches,
                   "seconds": elapsed, "matches_per_second": matches / elapsed,
                   "decisions_per_second": steps / elapsed}
            results.append(raw)
            print(json.dumps(raw), flush=True)
            for algorithm in args.algorithms:
                model = build_model(algorithm, env, device=args.device, n_steps=args.n_steps,
                                    batch_size=min(1024, n * args.n_steps), n_epochs=args.epochs)
                # Uma atualização de aquecimento, incluindo kernels CUDA/cuDNN.
                model.learn(total_timesteps=n * args.n_steps)
                counter = CountMatches()
                start = time.perf_counter()
                model.learn(total_timesteps=n * args.n_steps * args.updates,
                            callback=counter, reset_num_timesteps=False)
                if model.device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                result = {"algorithm": algorithm, "n_envs": n, "backend": args.backend,
                          "device": str(model.device), "matches": counter.matches,
                          "hands": counter.hands, "all_actions": counter.actions,
                          "seconds": elapsed, "matches_per_second": counter.matches / elapsed,
                          "decisions_per_second": n * args.n_steps * args.updates / elapsed,
                          "projected_matches_3h": round(counter.matches / elapsed * 10800)}
                results.append(result)
                print(json.dumps(result), flush=True)
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        finally:
            env.close()
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps({"args": vars(args), "results": results,
            "note": "Treino contra heurísticas; autoconfronto, checkpoints e avaliação reduzem a taxa."}, indent=2))


if __name__ == "__main__":
    main()
