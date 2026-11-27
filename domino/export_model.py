"""Exporta um checkpoint `team_recurrent` enxuto apenas para inferência (sem estado do otimizador)."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .game import Game
from .observation import observe
from .team_policy import load_team, save_team


def export_inference_checkpoint(source: str | Path, dest: str | Path) -> Path:
    agent, ckpt = load_team(source, device="cpu")
    cfg = dict(ckpt.get("config", {}))
    cfg["hidden_size"] = agent.policy.hidden_size
    cfg["input_mode"] = agent.policy.input_mode
    cfg["reset_per_hand"] = bool(agent.reset_per_hand)
    dest_path = Path(dest)
    save_team(
        agent.policy,
        dest_path,
        config=cfg,
        optimizer=None,
        matches=int(ckpt.get("matches", 0)),
        timesteps=int(ckpt.get("timesteps", 0)),
        equity_state=ckpt.get("equity_state"),
        extra={"inference_only": True, "exported_from": str(source)},
    )
    # Verifica paridade exata dos logits após recarga.
    reloaded, _ = load_team(dest_path, device="cpu")
    g = Game(42)
    obs = observe(g, g.actor)
    s1, s2 = {}, {}
    l1 = agent.single_logits(obs, s1, g.actor)
    l2 = reloaded.single_logits(obs, s2, g.actor)
    diff = float((l1 - l2).abs().max().item())
    if diff > 1e-6:
        raise RuntimeError(f"Divergência inesperada após exportação: max_abs_diff={diff}")
    return dest_path.with_suffix(".pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="runs/ppo_256_league_s42/latest")
    parser.add_argument("--dest", default="models/ppo_256_champion")
    args = parser.parse_args()
    out = export_inference_checkpoint(args.source, args.dest)
    size_mb = out.stat().st_size / (1024 * 1024)
    print(f"Exportado com sucesso: {out} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
