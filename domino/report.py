"""Exporta curva de avaliação e resumo, preservando os dados brutos em JSONL."""
import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    args = parser.parse_args()
    directory = Path(args.directory)
    events = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines() if line]
    evaluations = [e for e in events if e["event"] == "evaluation"]
    columns = ["matches", "timesteps", "win_rate", "ci_low", "ci_high", "eval_matches", "elapsed_seconds"]
    rows = [{**{k: e.get(k) for k in columns}, "ci_low": e["win_rate_ci95"][0],
             "ci_high": e["win_rate_ci95"][1]} for e in evaluations]
    with (directory / "evaluation.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    summary = {"latest": events[-1] if events else None, "evaluations": len(evaluations),
               "best_validation_win_rate": max((e["win_rate"] for e in evaluations), default=None)}
    (directory / "summary.json").write_text(json.dumps(summary, indent=2))
    if evaluations:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("CSV exportado. Instale matplotlib para gerar a figura.")
        else:
            x = [e["matches"] for e in evaluations]
            y = [e["win_rate"] for e in evaluations]
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.plot(x, y, marker="o", label="PPO vs counts; parceiro counts")
            ax.fill_between(x, [e["win_rate_ci95"][0] for e in evaluations],
                            [e["win_rate_ci95"][1] for e in evaluations], alpha=.2)
            ax.axhline(.5, color="gray", linestyle="--")
            ax.set(xlabel="Partidas concluídas no treinamento", ylabel="Taxa de vitória",
                   ylim=(0, 1), title="Validação em sementes fixas; IC 95% de Wilson")
            ax.legend()
            fig.tight_layout()
            fig.savefig(directory / "learning_curve.png", dpi=180)
            plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
