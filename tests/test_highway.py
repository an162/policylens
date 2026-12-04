"""Tests for the highway-env driving demo (skipped without the ``highway`` extra)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

pytest.importorskip("highway_env")

from policylens.highway import (  # noqa: E402
    ACTION_NAMES,
    GAP_CAP,
    DrivingPolicy,
    highway_state,
    load_highway_policy,
    make_env,
)

EXPECTED_KEYS = {
    "ego_speed",
    "lane_index",
    "gap_ahead",
    "closing_speed_ahead",
    "left_lane_free",
    "right_lane_free",
    "crashed",
}


def test_state_fn_keys_and_ranges():
    env = make_env()
    obs, info = env.reset(seed=0)
    n_lanes = env.unwrapped.config["lanes_count"]
    for _ in range(5):
        state = highway_state(env, obs, info)
        assert set(state) == EXPECTED_KEYS
        assert all(isinstance(v, float) for v in state.values())
        assert 0.0 <= state["lane_index"] < n_lanes
        assert 0.0 <= state["gap_ahead"] <= GAP_CAP
        assert state["left_lane_free"] in (0.0, 1.0)
        assert state["right_lane_free"] in (0.0, 1.0)
        if state["lane_index"] == 0:
            assert state["left_lane_free"] == 0.0
        if state["lane_index"] == n_lanes - 1:
            assert state["right_lane_free"] == 0.0
        obs, _, term, trunc, info = env.step(1)
        if term or trunc:
            break
    env.close()


def test_bundled_policy_shapes():
    policy = load_highway_policy()
    assert isinstance(policy, DrivingPolicy)
    single = policy(torch.zeros(5, 5))
    batch = policy(torch.zeros(3, 5, 5))
    assert single.shape == (1, len(ACTION_NAMES))
    assert batch.shape == (3, len(ACTION_NAMES))


def test_highway_demo_end_to_end(tmp_path):
    from policylens.dashboard import render_dashboard
    from policylens.pipeline import run_highway_demo
    from policylens.report import render_report

    analysis = run_highway_demo(n_episodes=2, seed=0)
    assert len(analysis.rollout) > 0
    assert set(analysis.rollout.state) >= EXPECTED_KEYS
    assert np.isfinite(analysis.sae_metrics.explained_variance)
    assert analysis.concept_ranking()
    dash = render_dashboard(analysis, tmp_path / "dashboard.html")
    report = render_report(analysis, tmp_path / "report.md")
    assert "lane_index" in dash.read_text(encoding="utf-8")
    assert "highway-fast-v0" in report.read_text(encoding="utf-8")
