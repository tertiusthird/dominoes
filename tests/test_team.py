import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from domino.decision_ppo import actor_objective
from domino.env import DominoEnv
from domino.game import Game, N_ACTIONS, KEEP
from domino.observation import observe
from domino.tactics import public_features, privileged_state
from domino.team_policy import TeamPolicy, TeamAgent, save_team, load_team
from domino.team_train import collect, batch, gae, update
from domino.team_evaluate import evaluate_duo


def test_actor_loss_invariant_to_forced_turns_and_padding():
    logp = torch.tensor([-.6, -.8], requires_grad=True)
    old = torch.tensor([-.7, -.7])
    advantages = torch.tensor([1., -1.])
    entropy = torch.tensor([.6, .7])
    expected = actor_objective(logp, old, entropy, advantages, torch.ones(2, dtype=torch.bool))
    extended = actor_objective(torch.cat([logp, torch.zeros(20)]), torch.cat([old, torch.zeros(20)]),
        torch.cat([entropy, torch.zeros(20)]), torch.cat([advantages, torch.full((20,), 100.)]),
        torch.tensor([True, True] + [False] * 20))
    for a, b in zip(expected, extended):
        torch.testing.assert_close(a, b)
    expected[0].backward()
    assert logp.grad.abs().sum() > 0
    zeros = actor_objective(logp, old, entropy, advantages, torch.zeros(2, dtype=torch.bool))
    assert all(torch.isfinite(x) and x == 0 for x in zeros)


def test_public_features_do_not_see_hidden_hands_but_critic_does():
    game = Game(12)
    if game.phase == "five":
        game.act(KEEP)
    game.act(game.legal_actions()[0])
    seat = game.actor
    clone = copy.deepcopy(game)
    other = (seat + 1) % 4
    private = next(iter(clone.hands[other]))
    sleeping = next(t for t in clone.sleep if t not in clone.public_sleep)
    clone.hands[other].remove(private)
    clone.hands[other].add(sleeping)
    clone.sleep.remove(sleeping)
    clone.sleep.add(private)
    for a, b in zip(public_features(observe(game, seat)), public_features(observe(clone, seat))):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(privileged_state(game, seat), privileged_state(clone, seat))


def test_distribution_stream_independent_of_bot_randomness():
    a, b = DominoEnv(), DominoEnv()
    a.reset(seed=9)
    b.reset(seed=9)
    b.np_random.random(1000)
    a.reset()
    b.reset()
    assert a.game_seed == b.game_seed
    # Abertura também não consome a sequência de embaralhamento.
    x, y = Game(81), Game(81)
    y.opening_team = 1
    for _ in range(20):
        y._select_opener()
    x._deal()
    y._deal()
    assert x.hands == y.hands and x.sleep == y.sleep


def test_gae_complete_terminal_returns():
    advantages, returns = gae([.1, -.2, .3], 1., 1.)
    np.testing.assert_allclose(returns, 1., atol=1e-6)
    np.testing.assert_allclose(advantages, [.9, 1.2, .7], atol=1e-6)


def test_team_rollout_private_memory_logprob_matches_full_sequence_and_updates(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(8)
    policy = TeamPolicy(16)
    episodes, outcomes = collect(policy, matches=2, seed_start=32, device="cpu")
    assert len(episodes) == 4 and len(outcomes) == 2
    assert episodes[0]["result"] == episodes[1]["result"]
    assert episodes[0]["seat"] % 2 == episodes[1]["seat"] % 2
    assert episodes[0]["seat"] != episodes[1]["seat"]
    data = batch(episodes, "cpu", .99)
    with torch.no_grad():
        logits, _, _ = policy.forward_actor(data["obs"], data["summary"], data["candidates"])
        logp = torch.distributions.Categorical(logits=logits).log_prob(data["action"])
    torch.testing.assert_close(logp[data["valid"]], data["old_logp"][data["valid"]], atol=2e-6, rtol=2e-5)
    before = {name: p.clone() for name, p in policy.named_parameters()}
    args = SimpleNamespace(device="cpu", epochs=2, sequence_batch=4, gae_lambda=.99, ent_coef=.01,
                           belief_coef=.05, teacher="counts")
    optimizer = torch.optim.Adam(policy.parameters(), lr=.001)
    stats = update(policy, optimizer, episodes, args, np.random.default_rng(8))
    assert all(np.isfinite(v) for v in stats.values())
    assert any(not torch.equal(before[n], p) for n, p in policy.named_parameters() if n.startswith("lstm."))
    assert any(not torch.equal(before[n], p) for n, p in policy.named_parameters() if n.startswith("critic."))
    actor_before = {n: p.clone() for n, p in policy.named_parameters() if not n.startswith("critic.")}
    update(policy, optimizer, episodes, args, np.random.default_rng(8), critic_only=True)
    assert all(torch.equal(actor_before[n], p) for n, p in policy.named_parameters() if n in actor_before)
    save_team(policy, tmp_path / "latest", config={"hidden_size": 16}, optimizer=optimizer, matches=2)
    agent, checkpoint = load_team(tmp_path / "latest")
    assert checkpoint["matches"] == 2
    obs = episodes[0]["rows"][0][0]
    action, _ = agent.predict(obs)
    assert obs[-N_ACTIONS + int(action)]
    # O crítico pode mudar completamente sem afetar a ação do ator.
    with torch.no_grad():
        for p in agent.policy.critic.parameters():
            p.fill_(100)
    action_after, _ = agent.predict(obs)
    assert action == action_after


def test_duo_evaluation_fixed_seeds_independent_of_batch_size():
    a = evaluate_duo(matches=8, seed=105, n_envs=2)
    b = evaluate_duo(matches=8, seed=105, n_envs=4)
    assert a["outcomes"] == b["outcomes"]
    assert a["win_rate"] == b["win_rate"]


def test_new_model_eval_and_frozen_partner(tmp_path):
    from domino.bots import ModelPlayer
    torch.set_num_threads(1)
    policy = TeamPolicy(16)
    save_team(policy, tmp_path / "model", config={"hidden_size": 16})
    player = ModelPlayer(tmp_path / "model")
    game = Game(2)
    obs = observe(game, game.actor)
    player.actor_logits(obs, 0)
    state = player.states[0][0].clone()
    player.actor_logits(obs, 2)
    torch.testing.assert_close(player.states[0][0], state)
    result = evaluate_duo(TeamAgent(policy), matches=4, n_envs=2)
    assert result["matches"] == 4


def test_decision_ppo_training_and_serialization(tmp_path):
    from domino.vector import make_vector
    from domino.policies import build_model, save_model, load_model
    from domino.decision_ppo import DecisionRecurrentPPO
    torch.set_num_threads(1)
    env = make_vector(2, backend="dummy", seed=23)
    model = build_model("recurrent", env, n_steps=16, batch_size=16, n_epochs=1,
                        hidden_size=16, decision_only=True)
    model.learn(total_timesteps=64)
    assert np.isfinite(model.logger.name_to_value["train/approx_kl"])
    save_model(model, tmp_path / "model", "recurrent")
    restored, _ = load_model(tmp_path / "model", env=env)
    assert isinstance(restored, DecisionRecurrentPPO)
    restored.learn(total_timesteps=32)
    env.close()


def test_transfer_preserves_pretrained_private_actor(tmp_path):
    from domino.vector import make_vector
    from domino.policies import build_model, save_model
    from domino.team_policy import transfer_recurrent_actor
    torch.set_num_threads(1)
    env = make_vector(2, backend="dummy", seed=9)
    old = build_model("recurrent", env, hidden_size=16, device="cpu")
    save_model(old, tmp_path / "source", "recurrent")
    new = TeamPolicy(16)
    transfer_recurrent_actor(new, tmp_path / "source")
    obs = env.reset()
    state = (torch.zeros(1, 2, 16), torch.zeros(1, 2, 16))
    with torch.no_grad():
        dist, _ = old.policy.get_distribution(torch.as_tensor(obs), state, torch.ones(2))
        public = [public_features(o) for o in obs]
        summary, candidate = [torch.as_tensor(np.stack(x))[:, None] for x in zip(*public)]
        logits, _, _ = new.forward_actor(torch.as_tensor(obs)[:, None], summary, candidate)
    torch.testing.assert_close(logits[:, 0].softmax(-1), dist.distribution.probs, atol=1e-6, rtol=1e-5)
    env.close()


def test_tactical_features_respect_known_pass_and_terminal_win():
    from domino.game import tile_id
    game = Game(6)
    game.actor, game.phase, game.heads = 0, "play", (2, 5)
    game.hands[0] = {tile_id(2, 5)}
    game.scores = [5, 0]
    game.absent[1][2] = game.absent[1][5] = True
    obs = observe(game, 0)
    _, features = public_features(obs)
    legal = game.legal_actions()
    assert all(features[a, 14] == 1 for a in legal)
    assert all(features[a, 7] == 1 for a in legal)


@pytest.mark.parametrize("version", [1, 2])
def test_replay_engine_versions(version):
    game = Game(91, rng_version=version)
    rng = np.random.default_rng(91)
    while not game.finished:
        game.act(int(rng.choice(game.legal_actions())))
    replay = Game(91, rng_version=version)
    for action in game.actions:
        replay.act(action)
    assert replay.results == game.results


def test_paired_comparison_checks_alignment_and_known_effect():
    from domino.experiment_report import paired_difference
    base = {"outcomes": [{"seed": i, "seat": i % 4, "win": False} for i in range(8)]}
    better = {"outcomes": [{"seed": i, "seat": i % 4, "win": True} for i in range(8)]}
    result = paired_difference(better, base, samples=256)
    assert result["difference"] == 1 and result["ci95"] == [1., 1.]
    better["outcomes"][0]["seed"] = 999
    with pytest.raises(ValueError, match="mesmas distribuições"):
        paired_difference(better, base)


def test_checkpoint_loading_preserves_experiment_randomness(tmp_path):
    import random
    from domino.vector import make_vector
    from domino.policies import build_model, save_model, load_model
    torch.set_num_threads(1)
    env = make_vector(1, backend="dummy", seed=9)
    source = build_model("recurrent", env, hidden_size=16, device="cpu", seed=42)
    save_model(source, tmp_path / "source", "recurrent")
    torch.manual_seed(123)
    np.random.seed(123)
    random.seed(123)
    expected = (torch.rand(5), np.random.rand(5), [random.random() for _ in range(5)])
    torch.manual_seed(123)
    np.random.seed(123)
    random.seed(123)
    load_model(tmp_path / "source")
    torch.testing.assert_close(torch.rand(5), expected[0])
    np.testing.assert_array_equal(np.random.rand(5), expected[1])
    assert [random.random() for _ in range(5)] == expected[2]
    env.close()


def test_sampled_teacher_hands_conserve_tiles_and_respect_passes():
    from domino.search_teacher import sample_hands, search_choices
    from domino.tactics import INCIDENCE
    rng = np.random.default_rng(71)
    game = Game(71)
    checked = 0
    while not game.finished and checked < 12:
        obs = observe(game, game.actor)
        hands, sleep = sample_hands(obs, rng)
        played = set(np.flatnonzero(obs[28:140].reshape(4, 28).sum(0)))
        all_tiles = [*hands, sleep, played]
        assert sum(map(len, all_tiles)) == 28
        assert set().union(*all_tiles) == set(range(28))
        np.testing.assert_array_equal([len(h) for h in hands], np.rint(obs[182:186] * 6))
        for relative in (1, 2, 3):
            missing = obs[140:168].reshape(4, 7)[relative].astype(bool)
            assert not INCIDENCE[list(hands[relative])][:, missing].any()
        known_sleep = set(np.flatnonzero(obs[200:228]))
        assert known_sleep <= sleep
        if game.phase == "play" and len(game.hands[game.actor]) <= 3 and sum(map(len, game.hands)) <= 12:
            choices = search_choices(obs, samples=2)
            assert set(choices) <= set(game.legal_actions())
            checked += 1
        game.act(int(rng.choice(game.legal_actions())))
    assert checked > 0


def test_search_teacher_demonstrations_keep_public_labels_after_storage():
    from domino.imitation import demonstration
    from domino.bots import baseline_choices
    episodes = demonstration(311, teacher="search")
    assert episodes
    for observations, targets, *_ in episodes:
        for obs, target in zip(observations, targets):
            assert set(np.flatnonzero(target)) == set(baseline_choices(obs, "search"))
