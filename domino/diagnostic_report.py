"""Figura comparando a validação original com as continuações controladas."""
import argparse
import json
from pathlib import Path


def evaluations(directory):
    path = Path(directory) / "metrics.jsonl"
    return [e for line in path.read_text().splitlines() if line
            for e in [json.loads(line)] if e["event"] == "evaluation"]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", default="runs/recurrent")
    parser.add_argument("--terminal", default="runs/ablation_terminal_fixed")
    parser.add_argument("--potential", default="runs/ablation_potential_fixed")
    parser.add_argument("--initial-matches", type=int, default=11000)
    parser.add_argument("--output", default="runs/diagnostics/plateau.png")
    args = parser.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    def draw(ax, data, label, offset=0):
        if not data:
            return
        x = [e["matches"] - offset for e in data]
        ax.plot(x, [e["win_rate"] for e in data], marker="o", label=label)
        ax.fill_between(x, [e["win_rate_ci95"][0] for e in data],
                        [e["win_rate_ci95"][1] for e in data], alpha=.15)
    draw(axes[0], evaluations(args.original), "Terminal + autoconfronto")
    draw(axes[1], evaluations(args.terminal), "Recompensa terminal", args.initial_matches)
    draw(axes[1], evaluations(args.potential), "Potencial de placar", args.initial_matches)
    axes[0].set(title="Treino original", xlabel="Partidas completas de treinamento",
                ylabel="Vitória contra counts (parceiro counts)")
    axes[1].set(title="Continuações do mesmo checkpoint", xlabel="Partidas adicionais após 11 mil")
    for ax in axes:
        ax.axhline(.5, color="gray", linestyle="--", linewidth=1, label="Referência de 50%")
        ax.set_ylim(.3, .65)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("Validação determinística: 512 partidas por ponto; faixas = IC 95% de Wilson", fontsize=11)
    fig.tight_layout()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
