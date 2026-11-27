import numpy as np
import pytest
from domino.env import DominoEnv
from domino.rewards import team_hand_potential


@pytest.mark.parametrize("scale", [0., .5, 1.])
@pytest.mark.parametrize("mode", ["potential", "team_potential"])
def test_potential_reward_telescopes_to_same_match_objective(scale, mode):
    rng = np.random.default_rng(45)
    for seed in range(10):
        env = DominoEnv(reward_mode=mode, potential_scale=scale)
        env.reset(seed=seed)
        initial_potential = env.reward_potential()
        total_reward = 0.
        while True:
            action = rng.choice(np.flatnonzero(env.action_masks()))
            _, reward, done, _, info = env.step(action)
            total_reward += reward
            if done:
                expected = 1. if info["match"]["win"] else -1.
                assert total_reward + initial_potential == pytest.approx(expected)
                assert env.reward_potential() == 0
                break
        env.close()


def test_potential_uses_only_public_score_and_seat():
    env = DominoEnv(reward_mode="potential", potential_scale=.5)
    env.reset(seed=24)
    env.game.scores = [2, 4]
    env.seat = 0
    assert env.score_potential() == pytest.approx(-1/6)
    env.seat = 1
    assert env.score_potential() == pytest.approx(1/6)


@pytest.mark.parametrize("before,after,expected", [
    # 0 joga, 1 passa, parceiro 2 (na frente) joga e 3 passa.
    ([3, 2, 2, 3], [2, 2, 1, 3], .013333333333333334),
    # 0 joga, 1 e 2 passam, 3 joga e fica com menos pedras que ambos da dupla.
    ([4, 3, 2, 2], [3, 3, 2, 1], -.01),
    # 0 avança enquanto 1, 2 e 3 passam; outra jogada de 0 terá novo avanço.
    ([2, 4, 5, 4], [1, 4, 5, 4], .011666666666666667),
])
def test_user_cooperation_examples(before, after, expected):
    assert team_hand_potential(after, 0) - team_hand_potential(before, 0) == pytest.approx(expected)


def test_opponent_play_is_not_penalized_when_our_finisher_advances_lead():
    before, after = [3, 5, 6, 6], [2, 5, 6, 5]
    assert team_hand_potential(after, 0) > team_hand_potential(before, 0)


def test_team_potential_is_shared_and_zero_sum():
    counts = [4, 3, 1, 5]
    values = [team_hand_potential(counts, seat) for seat in range(4)]
    assert values[0] == values[2]
    assert values[1] == values[3]
    assert values[0] == pytest.approx(-values[1])
