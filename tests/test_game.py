import copy
import random
import numpy as np
import pytest

from domino.game import Game, TILES, DOUBLES, PASS, KEEP, REDEAL, CEDE, finish_kind, tile_id
from domino.observation import observe, OBS_SIZE


@pytest.mark.parametrize("tile,heads,expected", [
    ((2, 3), (2, 5), ("normal", 1)),
    ((2, 2), (2, 5), ("carro", 2)),
    ((2, 5), (2, 5), ("la_e_lo", 3)),
    ((5, 5), (5, 5), ("cruzada", 4)),
    ((2, 3), (2, 2), ("normal", 1)),
])
def test_finish_classification(tile, heads, expected):
    assert finish_kind(tile_id(*tile), heads) == expected


def test_first_opening_highest_distributed_double():
    game = Game(42)
    if game.phase == "five":
        game.act(KEEP)
    largest = max(set(DOUBLES) - game.sleep)
    assert game.legal_actions() == [2 * largest]
    assert largest in game.hands[game.actor]
    assert game.public_sleep == {t for t in DOUBLES if t > largest}


def test_two_cessions_then_mandatory_opening():
    game = Game(1)
    game.opening_team = 0
    game.cessions = 0
    game._select_opener()
    first = game.actor
    game.act(CEDE)
    assert game.actor == (first + 2) % 4
    game.act(CEDE)
    assert game.actor == first
    assert CEDE not in game.legal_actions()
    with pytest.raises(ValueError):
        game.act(CEDE)


def test_pass_only_without_legal_play():
    game = Game(2)
    game.phase, game.actor, game.heads = "play", 0, (2, 5)
    game.hands[0] = {tile_id(0, 1)}
    assert game.legal_actions() == [PASS]
    game.act(PASS)
    assert game.actor == 1
    assert game.absent[0][2] and game.absent[0][5]
    game.actor = 0
    game.hands[0].add(tile_id(2, 3))
    assert PASS not in game.legal_actions()


def test_equal_heads_have_one_canonical_side():
    game = Game(1)
    game.phase, game.actor, game.heads = "play", 0, (5, 5)
    game.hands[0] = {tile_id(2, 5), tile_id(5, 5)}
    assert game.legal_actions() == [2 * tile_id(2, 5), 2 * tile_id(5, 5)]


def test_ties_accumulate_multiplier_and_reset_opening(monkeypatch):
    game = Game(4)
    game.hands = [{tile_id(0, 3)}, {tile_id(1, 2)}, {tile_id(4, 5)}, {tile_id(5, 6)}]
    monkeypatch.setattr(game, "_deal", lambda: None)
    game._close()
    assert game.multiplier == 2 and game.opening_team is None
    game._close()
    assert game.multiplier == 4 and game.scores == [0, 0]


def test_tied_minima_in_same_team_win(monkeypatch):
    game = Game(4)
    game.hands = [{tile_id(0, 3)}, {tile_id(4, 5)}, {tile_id(1, 2)}, {tile_id(5, 6)}]
    game.multiplier = 4
    monkeypatch.setattr(game, "_deal", lambda: None)
    game._close()
    assert game.scores == [4, 0]
    assert game.opening_team == 0 and game.multiplier == 1


def test_six_doubles_score_multiplier_and_win():
    game = Game(5)
    six = list(DOUBLES[:6])
    deck = six + [t for t in range(28) if t not in six]
    game.rng.shuffle = lambda values: values.__setitem__(slice(None), deck)
    game.scores = [2, 0]
    game.multiplier = 4
    game._deal()
    assert game.finished and game.winner == 0 and game.scores == [6, 0]
    assert game.results[-1]["kind"] == "six_doubles"
    assert game.opening_team == 0 and game.multiplier == 1


def test_five_doubles_optional_and_redeal_preserves_rights():
    game = Game(6)
    five = list(DOUBLES[:5]) + [tile_id(0, 1)]
    deck = five + [t for t in range(28) if t not in five]
    game.rng.shuffle = lambda values: values.__setitem__(slice(None), deck)
    game.opening_team, game.multiplier = 1, 4
    game._deal()
    assert game.phase == "five" and game.actor == 0
    assert game.legal_actions() == [KEEP, REDEAL]
    game.rng = random.Random(43)
    game.act(REDEAL)
    assert game.opening_team == 1 and game.multiplier == 4
    if game.phase == "five":
        game.act(KEEP)
    assert game.actor % 2 == 1


def test_six_doubles_end_hand_and_winning_team_opens_next():
    game = Game(5)
    six = list(DOUBLES[:6])
    decks = iter([six + [t for t in range(28) if t not in six], list(range(28))])
    game.rng.shuffle = lambda values: values.__setitem__(slice(None), next(decks))
    game.multiplier = 2
    old_round = game.round_number
    game._deal()
    assert not game.finished and game.scores == [2, 0]
    assert game.round_number == old_round + 2
    assert game.phase == "open" and game.actor % 2 == 0
    assert game.opening_team == 0 and game.multiplier == 1
    game.check_invariants()


@pytest.mark.parametrize("tile,heads,kind,points", [
    ((2, 3), (2, 5), "normal", 1), ((2, 2), (2, 5), "carro", 2),
    ((2, 5), (2, 5), "la_e_lo", 3), ((5, 5), (5, 5), "cruzada", 4),
])
def test_finishing_play_awards_team_and_resets_multiplier(monkeypatch, tile, heads, kind, points):
    game = Game(1)
    game.phase, game.actor, game.heads = "play", 2, heads
    game.hands[2] = {tile_id(*tile)}
    game.multiplier = 2
    monkeypatch.setattr(game, "_deal", lambda: None)
    game.act(2 * tile_id(*tile))
    assert game.scores[0] == points * 2
    assert game.results[-1]["kind"] == kind
    assert game.multiplier == 1 and game.opening_team == 0


def test_hidden_hands_and_sleep_do_not_leak():
    game = Game(12)
    if game.phase == "five":
        game.act(KEEP)
    game.act(game.legal_actions()[0])
    seat = game.actor
    other = (seat + 1) % 4
    clone = copy.deepcopy(game)
    private = next(iter(clone.hands[other]))
    sleeping = next(t for t in clone.sleep if t not in clone.public_sleep)
    clone.hands[other].remove(private)
    clone.hands[other].add(sleeping)
    clone.sleep.remove(sleeping)
    clone.sleep.add(private)
    np.testing.assert_array_equal(observe(game, seat), observe(clone, seat))


def test_random_games_conservation_and_exact_replay():
    rng = random.Random(7)
    for seed in range(100):
        game = Game(seed)
        while not game.finished:
            game.check_invariants()
            game.act(rng.choice(game.legal_actions()))
        game.check_invariants()
        replay = Game(seed)
        for action in game.actions:
            replay.act(action)
        assert replay.scores == game.scores
        assert replay.results == game.results


def test_environment_full_match_terminal_reward():
    from domino.env import DominoEnv
    env = DominoEnv(record=True)
    obs, _ = env.reset(seed=44)
    assert obs.shape == (OBS_SIZE,)
    while True:
        assert env.observation_space.contains(obs)
        mask = env.action_masks()
        np.testing.assert_array_equal(mask, obs[-60:].astype(bool))
        obs, reward, done, truncated, info = env.step(np.flatnonzero(mask)[0])
        if done:
            assert reward in (-1, 1) and not truncated
            assert "match" in info and "replay" in info
            assert max(info["match"]["scores"]) >= 6
            break
        assert reward == 0
