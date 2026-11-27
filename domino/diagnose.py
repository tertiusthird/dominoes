"""Compara snapshots imutáveis, modos da política e jogadores de referência."""
import argparse
import json
from pathlib import Path
import time

import torch

from .evaluate import evaluate
from .policies import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--matches", type=int, default=2048)
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=3_000_000)
    parser.add_argument("--opponent", default="counts")
    parser.add_argument("--partner", default="counts")
    parser.add_argument("--baselines", nargs="*", default=["random", "counts"])
    parser.add_argument("--modes", nargs="+", choices=["deterministic", "stochastic"],
                        default=["deterministic", "stochastic"])
    parser.add_argument("--output", default="runs/diagnostics/comparison.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    results = []
    def record(result):
        results.append(result)
        output.write_text(json.dumps({"args": vars(args), "results": results}, indent=2))
        print(json.dumps(result), flush=True)
    for name in args.baselines:
        torch.manual_seed(args.seed)
        result = evaluate(matches=args.matches, n_envs=args.n_envs, seed=args.seed,
                          baseline=name, opponent=args.opponent, partner=args.partner)
        record({"name": name, **result})
    for checkpoint in args.checkpoints:
        model, algorithm = load_model(checkpoint, args.device)
        for mode in args.modes:
            deterministic = mode == "deterministic"
            torch.manual_seed(args.seed)
            result = evaluate(model, algorithm, matches=args.matches, n_envs=args.n_envs,
                              seed=args.seed, opponent=args.opponent, partner=args.partner,
                              deterministic=deterministic)
            record({"name": str(checkpoint), "checkpoint_timesteps": model.num_timesteps, **result})
        del model


if __name__ == "__main__":
    main()
