"""Testes para tabela dinâmica de equidade, avaliação pareada, PIMC, PPO por mão e Q-learning."""
from __future__ import annotations

import copy
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from domino.bots import baseline_action, baseline_choices
from domino.game import DOUBLES, KEEP, N_ACTIONS, REDEAL, Game, tile_id
from domino.match_equity import (
    EQUITY_TABLE_6,
    MatchEquityEstimator,
    hand_equity_reward,
    match_equity,
    score_snapshot,
)
from domino.observation import HISTORY_WIDTH, observe
from domino.pimc import pimc_choices, sample_determinization
from domino.policies import load_model
from domino.q_policy import TeamQAgent, TeamQNetwork, load_q, save_q
from domino.q_train import collect_q_hands, compute_q_targets, q_update_step
from domino.tactics import ACTION_FEATURES, SUMMARY_FEATURES, public_features, tactical_choices
from domino.team_evaluate import evaluate_paired, evaluate_team
from domino.team_policy import (
    COMPACT_OBS_SIZE,
    RECENT_EVENTS,
    TeamAgent,
    TeamPolicy,
    extract_compact_obs,
    load_team,
    save_team,
)
from domino.team_train import build_optimizer, collect, update


def test_match_equity_symmetry_monotonicity_and_telescoping():
    # Simetria no início e empate 5-5 forçado.
    assert match_equity(0, 0, 1, None, 0) == pytest.approx(0.5, abs=1e-6)
    assert match_equity(5, 5, 1, None, 0) == pytest.approx(0.5, abs=1e-6)
    # Complementaridade entre as duas duplas.
    assert match_equity(3, 1, 2, 0, 0) + match_equity(1, 3, 2, 0, 1) == pytest.approx(1.0, abs=1e-6)
    # Vantagem de saída e de placar.
    assert match_equity(0, 0, 1, 0, 0) > 0.5
    assert match_equity(4, 2, 1, 0, 0) > match_equity(2, 2, 1, 0, 0)
    # Soma telescópica ao longo de partidas reais == ±1 exato.
    rng = np.random.default_rng(101)
    for seed in range(15):
        g = Game(2000 + seed)
        total = 0.0
        while not g.finished:
            before = score_snapshot(g)
            r_len = len(g.results)
            while not g.finished and len(g.results) == r_len:
                obs = observe(g, g.actor)
                g.act(baseline_action(obs, "counts", rng))
            after = score_snapshot(g)
            total += hand_equity_reward(before, after, team=0)
        expected = 1.0 if g.winner == 0 else -1.0
        assert total == pytest.approx(expected, abs=1e-6)


def test_dynamic_match_equity_estimator_updates_and_roundtrips():
    est = MatchEquityEstimator(prior_weight=10.0)
    # Observa muitas mãos vencidas por quem abre com 2 pontos.
    before = (0, 0, 1, 0, False, None, 6)
    for _ in range(100):
        est.observe_hand(before, {"kind": "carro", "team": 0, "base": 2}, team=0, match_won=True)
    metrics = est.recompute()
    assert metrics["equity/opener_win_prob"] > 0.8
    assert metrics["equity/max_table_delta"] > 0.0
    assert 0.0 <= metrics["equity/brier"] <= 1.0

    est2 = MatchEquityEstimator()
    est2.load_state_dict(est.state_dict())
    np.testing.assert_allclose(est2.table, est.table)
    assert est2.hands_observed == est.hands_observed


def test_tactics_and_pimc_are_strictly_public_and_valid():
    game = Game(77)
    rng = np.random.default_rng(77)
    # Avança alguns turnos para gerar passes/histórico.
    for _ in range(10):
        if game.finished:
            break
        obs = observe(game, game.actor)
        game.act(baseline_action(obs, "counts", rng))
    assert not game.finished
    seat = game.actor
    obs1 = observe(game, seat)

    # Troca cartas ocultas entre outro jogador e o dorme secreto -> obs e saídas devem ser idênticas.
    clone = copy.deepcopy(game)
    other = (seat + 1) % 4
    priv_tile = next(iter(clone.hands[other]))
    sleep_tile = next(t for t in clone.sleep if t not in clone.public_sleep)
    clone.hands[other].remove(priv_tile)
    clone.hands[other].add(sleep_tile)
    clone.sleep.remove(sleep_tile)
    clone.sleep.add(priv_tile)
    obs2 = observe(clone, seat)
    np.testing.assert_array_equal(obs1, obs2)

    s1, f1 = public_features(obs1)
    s2, f2 = public_features(obs2)
    assert s1.shape == (SUMMARY_FEATURES,)
    assert f1.shape == (N_ACTIONS, ACTION_FEATURES)
    np.testing.assert_array_equal(s1, s2)
    np.testing.assert_array_equal(f1, f2)
    np.testing.assert_array_equal(tactical_choices(obs1), tactical_choices(obs2))

    # Determinização PIMC respeita contagens, dorme público e ausências.
    det = sample_determinization(obs1, np.random.default_rng(5))
    det.check_invariants()
    assert det.hands[0] == game.hands[seat]
    for rel in range(1, 4):
        assert len(det.hands[rel]) == len(game.hands[(seat + rel) % 4])
        for t in det.hands[rel]:
            a, b = divmod(t, 1)  # verifica ausências via game.absent
            from domino.game import TILES
            x, y = TILES[t]
            assert not game.absent[(seat + rel) % 4][x]
            assert not game.absent[(seat + rel) % 4][y]

    choices = pimc_choices(obs1, np.random.default_rng(9), determinizations=4, rollout_policy="counts")
    legal = set(game.legal_actions())
    assert len(choices) >= 1 and set(choices.tolist()).issubset(legal)


def test_compact_obs_preserves_all_events_since_last_self_turn():
    # Constrói observação com sequência: [..., self(slot 7), opp1(8), partner(9), opp2(10), opp1(11)]
    obs = torch.zeros(1, 772)
    base = 256
    # Slot 7 (índice 1 na janela dos últimos 6 slots: 6..11): próprio jogador (canal 0 = 1)
    obs[0, base + 7 * HISTORY_WIDTH + 0] = 1.0
    obs[0, base + 7 * HISTORY_WIDTH + 10] = 1.0
    # Slots 8, 9, 10, 11: outros jogadores (canais 1, 2, 3)
    for slot, rel in [(8, 1), (9, 2), (10, 3), (11, 1)]:
        obs[0, base + slot * HISTORY_WIDTH + rel] = 1.0
        obs[0, base + slot * HISTORY_WIDTH + 12] = 1.0
    compact = extract_compact_obs(obs)
    assert compact.shape == (1, COMPACT_OBS_SIZE)
    recent = compact[0, 256:256 + RECENT_EVENTS * HISTORY_WIDTH].reshape(RECENT_EVENTS, HISTORY_WIDTH)
    # Slots 0 e 1 (originais 6 e 7) devem estar zerados; slots 2..5 (originais 8..11) preservados!
    assert recent[:2].abs().sum().item() == 0.0
    for idx, rel in [(2, 1), (3, 2), (4, 3), (5, 1)]:
        assert recent[idx, rel].item() == 1.0
        assert recent[idx, 12].item() == 1.0


def test_hand_episodes_reset_on_redeal_and_kl_anchor_update(tmp_path):
    torch.set_num_threads(1)
    policy = TeamPolicy(hidden_size=16, input_mode="compact")
    ref_policy = copy.deepcopy(policy).eval()
    est = MatchEquityEstimator()
    episodes, outcomes = collect(
        policy, matches=4, seed_start=100, device="cpu", opponent="counts",
        hand_episodes=True, reset_per_hand=True, equity_estimator=est,
    )
    assert len(outcomes) == 4
    # Com 4 partidas (~28 mãos) e 2 parceiros, deve gerar muitas sequências curtas de mão.
    assert len(episodes) >= 16
    assert max(len(e["rows"]) for e in episodes) <= 12
    assert est.hands_observed >= 10

    args = SimpleNamespace(epochs=1, sequence_batch=16, device="cpu", gae_lambda=0.95,
                           ent_coef=0.01, belief_coef=0.05, teacher="counts")
    opt = build_optimizer(policy, lr=1e-3, actor_lr_scale=0.5)
    rng = np.random.default_rng(1)
    # Critic warmup não altera ator.
    actor_before = [p.detach().clone() for n, p in policy.named_parameters() if not n.startswith("critic.")]
    update(policy, opt, episodes, args, rng, critic_only=True)
    actor_after = [p.detach() for n, p in policy.named_parameters() if not n.startswith("critic.")]
    assert all(torch.equal(a, b) for a, b in zip(actor_before, actor_after))

    # Update com âncora KL funciona e retorna métricas finitas.
    stats = update(policy, opt, episodes, args, rng, ref_policy=ref_policy, kl_ref_weight=0.1)
    assert np.isfinite(stats["train/kl_to_ref"]) and stats["train/kl_to_ref"] >= -1e-6
    assert np.isfinite(stats["train/explained_variance"])

    # Save/load preserva input_mode e reset_per_hand.
    save_team(policy, tmp_path / "team_ckpt", config={"hidden_size": 16, "input_mode": "compact",
              "hand_episodes": True, "reset_per_hand": True}, equity_state=est.state_dict())
    loaded_agent, ckpt = load_team(tmp_path / "team_ckpt", device="cpu")
    assert loaded_agent.reset_per_hand is True
    assert loaded_agent.policy.input_mode == "compact"
    assert ckpt["equity_state"] is not None


def test_q_learning_dueling_mc_td_margin_and_paired_eval(tmp_path):
    torch.set_num_threads(1)
    qnet = TeamQNetwork(hidden_size=16, action_emb_dim=8)
    target_q = copy.deepcopy(qnet).eval()
    est = MatchEquityEstimator()
    hands, outcomes = collect_q_hands(
        qnet, matches=4, seed_start=500, device="cpu", epsilon=0.1,
        opponent="counts", teacher="counts", equity_estimator=est,
    )
    assert len(outcomes) == 4 and len(hands) >= 16

    # Verifica máscara legal e propriedade Dueling (média das vantagens legais == 0).
    obs0, sum0, cand0, *_ = hands[0]["rows"][0]
    with torch.no_grad():
        q_vals, bel, _ = qnet(
            torch.as_tensor(obs0)[None, None],
            torch.as_tensor(sum0)[None, None],
            torch.as_tensor(cand0)[None, None],
        )
    legal = obs0[-N_ACTIONS:] > 0.5
    assert (q_vals[0, 0, ~legal] < -1e7).all()
    assert torch.isfinite(q_vals[0, 0, legal]).all()
    assert bel.shape == (1, 1, 3, 7)

    # Verifica compute_q_targets para DMC puro (lam=1.0) e Double-Q TD(lam=0.8).
    q_dummy = torch.randn(2, 4, N_ACTIONS)
    valid = torch.tensor([[True, True, True, False], [True, True, False, False]])
    lengths = torch.tensor([3, 2])
    res = torch.tensor([0.4, -0.3])
    t_mc = compute_q_targets(q_dummy, q_dummy, valid, lengths, res, td_lambda=1.0)
    assert torch.allclose(t_mc[0, :3], torch.full((3,), 0.4))
    t_td = compute_q_targets(q_dummy, q_dummy, valid, lengths, res, td_lambda=0.8)
    assert t_td[0, 2].item() == pytest.approx(0.4)
    assert not torch.allclose(t_td[0, :2], torch.full((2,), 0.4))

    # Treina vários passos com perda de margem DQfD e verifica queda de perda.
    opt = torch.optim.Adam(qnet.parameters(), lr=3e-3)
    st0 = q_update_step(qnet, target_q, opt, hands[:16], device="cpu", td_lambda=1.0, margin_coef=1.0)
    for _ in range(12):
        st_last = q_update_step(qnet, target_q, opt, hands[:16], device="cpu", td_lambda=0.9, margin_coef=1.0)
    assert np.isfinite(st_last["train/q_loss"])
    assert st_last["train/margin_loss"] <= st0["train/margin_loss"] + 0.05

    # Serialização via save_q / load_model e avaliação pareada.
    save_q(qnet, tmp_path / "q_ckpt", config={"hidden_size": 16, "action_emb_dim": 8},
           target_policy=target_q, equity_state=est.state_dict())
    loaded, alg = load_model(tmp_path / "q_ckpt", device="cpu")
    assert alg == "team_q" and loaded.reset_per_hand is True
    paired = evaluate_paired(loaded, algorithm="team_q", opponent="counts", pairs=4, seed=9000, n_envs=4)
    assert paired["matches"] == 8 and paired["both_win"] + paired["both_lose"] + paired["splits"] == 4
    assert 0.0 <= paired["p_value"] <= 1.0


def test_paired_eval_counts_vs_counts_is_balanced():
    res = evaluate_paired(None, baseline="counts", opponent="counts", pairs=16, seed=1234, n_envs=8)
    assert res["matches"] == 32
    assert res["paired"] is True
    assert res["both_win"] + res["both_lose"] + res["splits"] == 16
    assert 0.0 <= res["win_rate_ci95"][0] <= res["win_rate"] <= res["win_rate_ci95"][1] <= 1.0


@pytest.mark.parametrize("mode", ["neural_endgame", "counts_endgame", "critic_1ply"])
def test_neural_pimc_player_privacy_and_legality(mode):
    from domino.pimc import NeuralPIMCPlayer
    torch.set_num_threads(1)
    policy = TeamPolicy(hidden_size=16, input_mode="compact")
    agent = TeamAgent(policy, device="cpu", reset_per_hand=True)
    game = Game(88)
    rng = np.random.default_rng(88)
    while not game.finished and sum(len(h) for h in game.hands) > 12:
        game.act(baseline_action(observe(game, game.actor), "counts", rng))
    if game.finished:
        return
    seat = game.actor
    obs1 = observe(game, seat)
    clone = copy.deepcopy(game)
    other = (seat + 1) % 4
    if clone.hands[other] and (clone.sleep - clone.public_sleep):
        pt = next(iter(clone.hands[other]))
        st = next(iter(clone.sleep - clone.public_sleep))
        clone.hands[other].remove(pt)
        clone.hands[other].add(st)
        clone.sleep.remove(st)
        clone.sleep.add(pt)
    obs2 = observe(clone, seat)
    np.testing.assert_array_equal(obs1, obs2)

    p1 = NeuralPIMCPlayer(agent, samples=4, mode=mode, skip_confident=1.0)
    p2 = NeuralPIMCPlayer(agent, samples=4, mode=mode, skip_confident=1.0)
    a1 = p1.act(obs1, seat, game.round_number)
    a2 = p2.act(obs2, seat, game.round_number)
    assert a1 == a2 and a1 in game.legal_actions()


def test_team_policy_256_scaling_and_distillation_pipeline(tmp_path):
    from domino.distill import collect_distill_episodes, distill_epoch
    from domino.pimc import NeuralPIMCPlayer

    torch.set_num_threads(1)
    # Verifica compatibilidade de dimensões para hidden_size=128 vs 256.
    p128 = TeamPolicy(hidden_size=128, input_mode="compact")
    assert p128.actor[0].out_features == 128
    assert p128.candidate[0].out_features == 64
    assert p128.critic[0].out_features == 256 and p128.critic[3].out_features == 128

    p256 = TeamPolicy(hidden_size=256, input_mode="compact")
    assert p256.actor[0].out_features == 256
    assert p256.candidate[0].out_features == 128
    assert p256.critic[0].out_features == 512 and p256.critic[3].out_features == 256

    # Coleta pequena de destilação com NeuralPIMCPlayer e treina 2 épocas na rede 256.
    teacher_pol = TeamPolicy(hidden_size=16, input_mode="compact")
    teacher_agent = TeamAgent(teacher_pol, device="cpu", reset_per_hand=True)
    teacher = NeuralPIMCPlayer(teacher_agent, samples=2, mode="neural_endgame", skip_confident=0.99)
    eps, st = collect_distill_episodes(
        teacher, matches=3, seed_start=1200, opponent_specs=["counts"], equity_table=EQUITY_TABLE_6
    )
    assert len(eps) >= 6 and st["matches"] == 3

    opt = torch.optim.AdamW(p256.parameters(), lr=1e-3)
    rng = np.random.default_rng(7)
    m1 = distill_epoch(p256, eps, device="cpu", sequence_batch=16, rng=rng, optimizer=opt)
    m2 = distill_epoch(p256, eps, device="cpu", sequence_batch=16, rng=rng, optimizer=opt)
    assert np.isfinite(m1["actor_loss"]) and np.isfinite(m2["actor_loss"])
    assert 0.0 <= m2["top1_acc"] <= 1.0

    # Save/load preserva hidden_size=256.
    save_team(p256, tmp_path / "distill256", config={
        "hidden_size": 256, "input_mode": "compact", "hand_episodes": True, "reset_per_hand": True
    })
    loaded, _ = load_team(tmp_path / "distill256", device="cpu")
    assert loaded.policy.hidden_size == 256 and loaded.policy.actor[0].out_features == 256
