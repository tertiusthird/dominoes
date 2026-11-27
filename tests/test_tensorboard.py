import json
import pytest

pytest.importorskip("tensorboard")
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from domino.tensorboard import JsonlBridge, event_scalars


def test_evaluation_and_rollout_metrics_are_distinct():
    scalars = event_scalars({"event": "evaluation", "matches": 10000, "timesteps": 420000,
        "eval_matches": 512, "win_rate": .6, "win_rate_ci95": [.55, .65],
        "by_seat": {"0": {"matches": 128, "wins": 80}}})
    assert scalars["evaluation/win_rate"] == .6
    assert scalars["counters/matches"] == 10000
    assert scalars["evaluation/eval_matches"] == 512
    assert "rollout/recent_win_rate" not in scalars
    assert event_scalars({"event": "progress", "recent_win_rate": None,
                          "training": {"train/entropy_loss": -.3}})["train/entropy"] == .3


def test_bridge_backfill_partial_line_and_restart_without_duplicates(tmp_path):
    source = tmp_path / "metrics.jsonl"
    destination = tmp_path / "events"
    first = {"event": "progress", "matches": 100, "timesteps": 4200,
             "recent_win_rate": .45, "training": {"train/value_loss": .2}}
    second = {"event": "evaluation", "matches": 200, "timesteps": 8400,
              "eval_matches": 32, "win_rate": .5, "win_rate_ci95": [.3, .7]}
    source.write_text(json.dumps(first) + "\n" + json.dumps(second))
    bridge = JsonlBridge(source, destination)
    assert bridge.poll() == 1
    assert bridge.poll() == 0
    bridge.close()
    with source.open("a") as stream:
        stream.write("\n")
    bridge = JsonlBridge(source, destination)
    assert bridge.poll() == 1
    bridge.close()
    accumulator = EventAccumulator(str(destination), size_guidance={"scalars": 0}).Reload()
    counters = accumulator.Scalars("counters/matches")
    assert [(e.step, e.value) for e in counters] == [(100, 100), (200, 200)]
    evaluation = accumulator.Scalars("evaluation/win_rate")
    assert len(evaluation) == 1 and evaluation[0].step == 200
    with pytest.raises(ValueError, match="outro arquivo/eixo"):
        JsonlBridge(source, destination, axis="timesteps")
