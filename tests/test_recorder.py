import numpy as np
import pytest
import torch

from policylens import ActivationRecorder, Rollout, record_rollouts
from policylens.demo import STATE_NAMES, DemoPolicy, cartpole_state, load_demo_policy, make_env


def test_activation_recorder_default_layers_and_shapes():
    model = DemoPolicy(hidden=8)
    with ActivationRecorder(model) as rec:
        assert rec.layers == ["net.1", "net.3"]
        model(torch.zeros(3, 4))
        acts = rec.pop()
    assert set(acts) == {"net.1", "net.3"}
    assert acts["net.1"].shape == (3, 8)
    # hooks removed after exit
    model(torch.zeros(1, 4))
    assert rec.pop() == {}


def test_activation_recorder_unknown_layer():
    with pytest.raises(KeyError):
        ActivationRecorder(DemoPolicy(), ["nope"])


def test_record_rollouts_consistency():
    env = make_env()
    model = DemoPolicy(hidden=16)
    ro = record_rollouts(env, model, n_episodes=3, state_fn=cartpole_state, seed=1)
    n = len(ro)
    assert ro.n_episodes == 3
    assert ro.observations.shape == (n, 4)
    assert ro.activations["net.3"].shape == (n, 16)
    assert set(ro.state) == set(STATE_NAMES)
    assert ro.dones.sum() == 3
    np.testing.assert_allclose(ro.state["pole_angle"], ro.observations[:, 2], rtol=1e-6)
    # recorded activations match a fresh forward pass
    with ActivationRecorder(model, ["net.3"]) as rec:
        model(torch.as_tensor(ro.observations))
        np.testing.assert_allclose(rec.pop()["net.3"], ro.activations["net.3"], atol=1e-5)


def test_rollout_save_load_and_episode(tmp_path):
    ro = record_rollouts(make_env(), DemoPolicy(), n_episodes=2, state_fn=cartpole_state)
    path = ro.save(tmp_path / "r.npz")
    back = Rollout.load(path)
    assert len(back) == len(ro)
    np.testing.assert_array_equal(back.activations["net.1"], ro.activations["net.1"])
    np.testing.assert_array_equal(back.state["cart_position"], ro.state["cart_position"])
    ep1 = back.episode(1)
    assert (ep1.episode_ids == 1).all() and ep1.steps[0] == 0
    np.testing.assert_allclose(back.episode_returns().sum(), ro.rewards.sum())


def test_pretrained_demo_policy_balances_pole():
    ro = record_rollouts(make_env(), load_demo_policy(), n_episodes=3, seed=123)
    assert ro.episode_returns().min() >= 400


def test_sb3_adapter():
    sb3 = pytest.importorskip("stable_baselines3")
    from policylens.adapters import from_sb3

    env = make_env()
    model = sb3.PPO("MlpPolicy", env, n_steps=64, batch_size=32, seed=0, device="cpu")
    module, act_fn = from_sb3(model)
    layer = "policy.mlp_extractor.policy_net.1"
    ro = record_rollouts(env, module, act_fn=act_fn, n_episodes=1, layers=[layer])
    assert ro.activations[layer].shape == (len(ro), 64)
    # predict() acts greedily on the same logits the wrapper exposes
    with torch.no_grad():
        logits = module(torch.as_tensor(ro.observations))
    np.testing.assert_array_equal(logits.argmax(1).numpy(), ro.actions)


def test_sb3_full_pipeline():
    sb3 = pytest.importorskip("stable_baselines3")
    from policylens.adapters import from_sb3
    from policylens.pipeline import analyze

    for algo in ("PPO", "DQN"):
        model = getattr(sb3, algo)("MlpPolicy", make_env(), seed=0, device="cpu")
        module, act_fn = from_sb3(model)
        layer = "policy.mlp_extractor.policy_net.1" if algo == "PPO" else "policy.q_net.q_net.1"
        a = analyze(module, make_env(), layer=layer, act_fn=act_fn, n_episodes=2,
                    state_fn=cartpole_state, sae_kwargs={"epochs": 10})
        assert a.attribution.completeness_gap() < 1e-4
        assert a.labels
