import json

import numpy as np
import pytest
import torch

from domino.bots import baseline_action, baseline_choices
from domino.game import N_ACTIONS
from domino.imitation import (collect_dataset, demonstration, imitation_loss, load_sequences,
                              run_epoch, sequence_actor_logits, sequence_batch)
from domino.policies import build_model, save_model, warm_start
from domino.vector import make_vector


def test_demonstrations_preserve_turns_privacy_and_tied_targets():
    episodes = demonstration(123)
    assert len(episodes) == 4
    for obs, targets, result, seed, seat in episodes:
        assert obs.dtype == np.float16
        assert seed == 123 and result in (-1., 1.)
        assert np.all(targets.sum(1) >= 1)
        assert not np.any(targets & ~(obs[:, -N_ACTIONS:] > .5))
        assert np.any(obs[:, -N_ACTIONS:].sum(1) == 1)
        for observation, target in zip(obs, targets):
            expected = baseline_choices(observation, "counts")
            assert set(np.flatnonzero(target)) == set(expected)
            assert baseline_action(observation, "counts", np.random.default_rng(5)) in expected
    # Parceiros recebem o mesmo desfecho, mantendo trajetórias próprias.
    assert episodes[0][2] == episodes[2][2] == -episodes[1][2]


def test_collection_splits_games_and_roundtrips(tmp_path):
    manifest = collect_dataset(tmp_path, train_matches=2, validation_matches=1,
                               test_matches=1, workers=1, shard_matches=2)
    seeds = []
    for split in ("train", "validation", "test"):
        episodes = load_sequences(manifest, split)
        assert episodes and all(len(e[0]) == len(e[1]) for e in episodes)
        seeds.append(set().union(*(set(np.load(s["path"])["game_seeds"])
                                   for s in manifest["splits"][split])))
    assert not (seeds[0] & seeds[1] or seeds[0] & seeds[2] or seeds[1] & seeds[2])
    assert json.loads((tmp_path / "manifest.json").read_text()) == manifest


def test_imitation_ignores_forced_moves_and_padding_accepts_all_ties():
    obs = torch.zeros(1, 3, 772)
    obs[0, 0, -N_ACTIONS:][:3] = 1
    obs[0, 1, -N_ACTIONS] = 1
    valid = torch.tensor([[True, True, False]])
    targets = torch.zeros(1, 3, N_ACTIONS, dtype=torch.bool)
    targets[0, 0, 0:2] = True
    targets[0, 1, 0] = True
    logits = torch.zeros(1, 3, N_ACTIONS, requires_grad=True)
    loss, correct, count = imitation_loss(logits, targets, obs, valid)
    assert count == 1 and correct == 1
    loss.backward()
    assert logits.grad[0, 0].abs().sum() > 0
    assert logits.grad[0, 1:].abs().sum() == 0


def test_full_sequence_matches_recurrent_prediction_including_forced_turns():
    torch.set_num_threads(1)
    env = make_vector(1, backend="dummy", seed=9)
    model = build_model("recurrent", env, hidden_size=16, device="cpu")
    episode = demonstration(42)[0][:3]
    obs, _, valid, _ = sequence_batch([episode], "cpu")
    with torch.no_grad():
        expected = sequence_actor_logits(model.policy, obs).softmax(-1)
        state = (torch.zeros(1, 1, 16), torch.zeros(1, 1, 16))
        for index in range(obs.shape[1]):
            distribution, state = model.policy.get_distribution(
                obs[:, index], state, torch.tensor([index == 0]))
            torch.testing.assert_close(expected[:, index], distribution.distribution.probs,
                                       rtol=1e-5, atol=1e-6)
    env.close()


def test_supervision_learns_real_domino_and_critic_does_not_change_actor(tmp_path):
    torch.set_num_threads(1)
    env = make_vector(1, backend="dummy", seed=9)
    model = build_model("recurrent", env, hidden_size=16, device="cpu")
    episodes = [e[:3] for seed in range(8) for e in demonstration(seed)]
    before = run_epoch(model, episodes, batch_size=32)["loss"]
    actor = [p for name, p in model.policy.named_parameters()
             if name.startswith(("lstm_actor.", "mlp_extractor.policy_net.", "action_net."))]
    optimizer = torch.optim.Adam(actor, lr=.01)
    rng = np.random.default_rng(4)
    for _ in range(12):
        run_epoch(model, episodes, batch_size=32, optimizer=optimizer, rng=rng)
    assert run_epoch(model, episodes, batch_size=32)["loss"] < before * .9
    saved_actor = [p.detach().clone() for p in actor]
    # Gradientes antigos do ator não podem interferir no treinamento do crítico.
    model.policy.zero_grad(set_to_none=True)
    critic = [p for name, p in model.policy.named_parameters()
              if name.startswith(("lstm_critic.", "mlp_extractor.value_net.", "value_net."))]
    run_epoch(model, episodes, batch_size=32, optimizer=torch.optim.Adam(critic, lr=.001), rng=rng, critic=True)
    assert all(torch.equal(a, b) for a, b in zip(actor, saved_actor))
    save_model(model, tmp_path / "expert", "recurrent", {"matches": 6000})
    fresh = build_model("recurrent", env, hidden_size=16, device="cpu", learning_rate=.0001, gae_lambda=.99)
    warm_start(fresh, tmp_path / "expert", "recurrent")
    assert fresh.num_timesteps == 0 and fresh.gae_lambda == .99
    assert not fresh.policy.optimizer.state
    assert fresh.policy.optimizer.param_groups[0]["lr"] == .0001
    for name, weight in fresh.policy.state_dict().items():
        torch.testing.assert_close(weight, model.policy.state_dict()[name])
    env.close()
