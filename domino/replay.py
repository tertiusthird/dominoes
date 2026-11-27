import argparse
import json
from pathlib import Path
from .game import Game


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    args = parser.parse_args()
    record = json.loads(Path(args.path).read_text())
    game = Game(record["seed"], rng_version=record.get("engine_rng_version", 1))
    for action in record["actions"]:
        game.act(action)
        game.check_invariants()
    assert game.finished
    assert game.results == record["results"]
    print(json.dumps({"verified": True, "winner": game.winner,
                      "scores": game.scores, "hands": game.round_number}, indent=2))


if __name__ == "__main__":
    main()
