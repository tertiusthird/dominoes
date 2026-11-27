import numpy as np
import pytest
import torch
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from domino.game import N_ACTIONS
from domino.policies import build_model, save_model, load_model
from domino.policies import MaskedRecurrentPolicy
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy
from domino.vector import make_vector
from domino.bots import ModelPlayer


@pytest.mark.parametrize("algorithm", ["ppo", "recurrent"])
def test_training_mask_serialization_and_resume(tmp_path, algorithm):
    torch.set_num_threads(1)
    env = make_vector(2, backend="dummy", seed=9)
    model = build_model(algorithm, env, device="cpu", n_steps=16, batch_size=16,
                        n_epochs=1, hidden_size=16)
    before = [p.detach().clone() for p in model.policy.parameters()]
    model.learn(total_timesteps=64)
    assert any(not torch.equal(a, b) for a, b in zip(before, model.policy.parameters()))
    assert all(torch.isfinite(p).all() for p in model.policy.parameters())
    obs = env.reset()
    if algorithm == "recurrent":
        actions, _ = model.predict(obs, episode_start=np.ones(2, bool))
    else:
        actions, _ = model.predict(obs, action_masks=obs[:, -N_ACTIONS:].astype(bool))
    assert all(obs[i, -N_ACTIONS + int(a)] for i, a in enumerate(actions))
    save_model(model, tmp_path / "checkpoint", algorithm)
    loaded, kind = load_model(tmp_path / "checkpoint", env=env)
    assert kind == algorithm
    loaded.learn(total_timesteps=32, reset_num_timesteps=False)
    assert loaded.num_timesteps >= 96
    env.close()


@pytest.mark.parametrize("internal_reset", [False, True])
def test_batched_lstm_matches_upstream_outputs_states_and_gradients(internal_reset):
    torch.set_num_threads(1)
    torch.manual_seed(55)
    lstm = torch.nn.LSTM(5, 7)
    features = torch.randn(12, 5, requires_grad=True)
    states = (torch.randn(1, 3, 7), torch.randn(1, 3, 7))
    starts = torch.zeros(3, 4)
    starts[0, 0] = starts[2, 0] = 1
    if internal_reset:
        starts[1, 2] = 1
    expected, expected_states = RecurrentActorCriticPolicy._process_sequence(
        features, states, starts.flatten(), lstm)
    expected.sum().backward()
    gradient = features.grad.clone()
    features.grad.zero_()
    actual, actual_states = MaskedRecurrentPolicy._process_sequence(features, states, starts.flatten(), lstm)
    actual.sum().backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_states[0], expected_states[0])
    torch.testing.assert_close(actual_states[1], expected_states[1])
    torch.testing.assert_close(features.grad, gradient)


def test_recurrent_mask_log_probs_match_training_and_sampling():
    torch.set_num_threads(1)
    env = make_vector(2, backend="dummy", seed=18)
    model = build_model("recurrent", env, device="cpu", n_steps=8, batch_size=16,
                        hidden_size=16, n_epochs=1)
    policy = model.policy
    obs = torch.as_tensor(env.reset())
    shape = (1, 2, 16)
    states = RNNStates((torch.zeros(shape), torch.zeros(shape)),
                       (torch.zeros(shape), torch.zeros(shape)))
    starts = torch.ones(2)
    actions, _, sampling_logp, _ = policy.forward(obs, states, starts)
    _, training_logp, entropy = policy.evaluate_actions(obs, actions, states, starts)
    torch.testing.assert_close(sampling_logp, training_logp)
    assert torch.isfinite(entropy).all()
    dist, _ = policy.get_distribution(obs, states.pi, starts)
    mask = obs[:, -N_ACTIONS:].bool()
    assert (dist.distribution.probs[~mask] == 0).all()
    # Padding do buffer recorrente não pode introduzir NaNs.
    padded = torch.zeros_like(obs)
    _, logp, entropy = policy.evaluate_actions(padded, torch.zeros(2), states, starts)
    assert torch.isfinite(logp).all() and torch.isfinite(entropy).all()
    env.close()


@pytest.mark.parametrize("algorithm", ["ppo", "recurrent"])
def test_frozen_cpu_actor_matches_policy_and_keeps_private_memory(tmp_path, algorithm):
    torch.set_num_threads(1)
    env = make_vector(1, backend="dummy", seed=6)
    model = build_model(algorithm, env, device="cpu", n_steps=8, batch_size=8, hidden_size=16)
    save_model(model, tmp_path / "snapshot", algorithm)
    player = ModelPlayer(tmp_path / "snapshot")
    obs = env.reset()[0]
    state = (torch.zeros(1, 1, 16), torch.zeros(1, 1, 16))
    for step in range(3):
        tensor = torch.as_tensor(obs).unsqueeze(0)
        with torch.no_grad():
            if algorithm == "recurrent":
                distribution, state = model.policy.get_distribution(tensor, state, torch.tensor([step == 0]))
            else:
                distribution = model.policy.get_distribution(tensor, action_masks=obs[-N_ACTIONS:].astype(bool)[None])
        actual = player.actor_logits(obs, 0).softmax(-1)
        torch.testing.assert_close(actual, distribution.distribution.probs[0], atol=1e-6, rtol=1e-5)
    if algorithm == "recurrent":
        original_h = player.states[0][0].clone()
        player.actor_logits(obs, 2)
        torch.testing.assert_close(player.states[0][0], original_h)
        assert not torch.equal(player.states[0][0], player.states[2][0])
    player.reset()
    assert not player.states
    env.close()
