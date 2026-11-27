"""Relatório da bateria: curvas por semente e comparações pareadas nos testes."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import time

import numpy as np


def paired_difference(first, second, samples=4000):
    """Bootstrap por distribuição independente, após alinhar chave/assento."""
    def mapping(result):
        return {(r["seed"], r.get("seat", r.get("team"))): float(r["win"]) for r in result["outcomes"]}
    a, b = mapping(first), mapping(second)
    if a.keys() != b.keys():
        raise ValueError("Testes não usam as mesmas distribuições e assentos")
    differences = np.array([a[key] - b[key] for key in sorted(a)])
    rng = np.random.default_rng(20261125)
    # Lotes limitam o uso de RAM para testes grandes.
    means = np.concatenate([differences[rng.integers(len(differences), size=(min(128, samples - i), len(differences)))].mean(1)
                            for i in range(0, samples, 128)])
    return {"difference": float(differences.mean()), "ci95": np.quantile(means, [.025, .975]).tolist(),
            "matched_games": len(differences)}


def report(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root = Path(root)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    grouped = defaultdict(list)
    for folder in sorted(root.iterdir()):
        path = folder / "metrics.jsonl"
        if not folder.is_dir() or not path.exists():
            continue
        events = []
        for line in path.read_text().splitlines():
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if value["event"] == "evaluation":
                events.append(value)
        if not events:
            continue
        team = folder.name.startswith("team_")
        variant = folder.name.rsplit("_s", 1)[0]
        values = [e["opponents"]["counts"]["win_rate"] if team else e["win_rate"] for e in events]
        grouped[variant].append(values[-1])
        axis = axes[int(team)]
        axis.plot([e["matches"] for e in events], np.array(values) * 100, marker=".", linewidth=1,
                  alpha=.7, label=folder.name)
    for axis, title in zip(axes, ("PPO recorrente: um jogador + parceiro counts", "PPO: dois parceiros aprendendo")):
        axis.axhline(50, color="gray", linestyle="--", linewidth=.8)
        axis.set(title=title, xlabel="Partidas de treinamento", ylabel="Vitórias na validação (%)", ylim=(30, 70))
        axis.grid(alpha=.2)
        if axis.lines and axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=6)
    fig.suptitle("Validação contra counts — avaliações pequenas têm incerteza; não é teste final")
    fig.savefig(root / "learning_curves.png", dpi=150)
    plt.close(fig)
    statistics = {key: {"training_seeds": len(values), "validation_mean": float(np.mean(values)),
                         "validation_min": float(min(values)), "validation_max": float(max(values))}
                  for key, values in grouped.items()}
    comparisons = {}
    for folder in sorted(root.glob("sb3_choices_*_s*")):
        seed = folder.name.rsplit("_s", 1)[1]
        candidate = folder / "independent_test.json"
        control = root / f"sb3_all_turns_l095_s{seed}" / "independent_test.json"
        if candidate.exists() and control.exists():
            comparisons[folder.name] = paired_difference(json.loads(candidate.read_text()), json.loads(control.read_text()))
    for folder in sorted(root.glob("team_central*_s*")):
        seed = folder.name.rsplit("_s", 1)[1]
        candidate = folder / "independent_test.json"
        control = root / f"team_local_s{seed}" / "independent_test.json"
        if candidate.exists() and control.exists():
            first, second = json.loads(candidate.read_text()), json.loads(control.read_text())
            comparisons[folder.name] = paired_difference(first["opponents"]["counts"], second["opponents"]["counts"])
    output = {"validation_by_variant": statistics, "paired_independent_tests": comparisons,
              "note": "Comparações exploratórias; várias configurações e poucas sementes exigem confirmação."}
    temporary = root / "analysis.tmp.json"
    temporary.write_text(json.dumps(output, indent=2))
    temporary.replace(root / "analysis.json")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--interval", type=float, default=30)
    args = parser.parse_args()
    root = Path(args.root)
    (root / "monitor.pid").write_text(str(os.getpid()))
    while True:
        result = report(root)
        status = json.loads((root / "status.json").read_text())
        warnings = []
        for name, active in status.get("active", {}).items():
            try:
                os.kill(active["pid"], 0)
            except ProcessLookupError:
                warnings.append(f"Processo {name} terminou; aguardando atualização do supervisor")
        if status.get("failed"):
            warnings.append("Há execuções com falha; consulte status.json e os logs correspondentes")
        health = {"updated_at": time.time(), "supervisor_phase": status["phase"],
                  "active": list(status.get("active", {})), "warnings": warnings,
                  "completed_processes": len(status.get("completed", []))}
        temporary = root / "health.tmp.json"
        temporary.write_text(json.dumps(health, indent=2))
        temporary.replace(root / "health.json")
        print(json.dumps(health), flush=True)
        if not args.follow or status["phase"] not in ("running", "stopping"):
            if not args.follow:
                print(json.dumps(result, indent=2))
            break
        time.sleep(max(1, min(args.interval, 60)))


if __name__ == "__main__":
    main()
