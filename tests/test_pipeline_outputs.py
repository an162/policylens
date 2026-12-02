import json
import re

import numpy as np
import pytest

from policylens.cli import main
from policylens.dashboard import dashboard_data, render_dashboard
from policylens.demo import cartpole_state, load_demo_policy, make_env
from policylens.pipeline import Analysis, analyze
from policylens.report import markdown_to_html, render_report, report_markdown


@pytest.fixture(scope="module")
def analysis() -> Analysis:
    return analyze(
        load_demo_policy(),
        make_env(),
        layer="net.3",
        n_episodes=2,
        state_fn=cartpole_state,
        seed=1,
        action_names={0: "push left", 1: "push right"},
        sae_kwargs={"epochs": 30},
        env_id="CartPole-v1",
    )


def test_analyze_is_consistent(analysis: Analysis) -> None:
    n = len(analysis.rollout)
    assert analysis.feature_acts.shape == (n, analysis.sae.n_features)
    assert analysis.attribution.completeness_gap() < 1e-4
    total = sum(analysis.concept_contrib.values())
    np.testing.assert_allclose(total, analysis.attribution.feature_contrib.sum(axis=1), atol=1e-5)
    assert analysis.meta["n_steps"] == n
    assert analysis.meta["sae_settings"]["epochs"] == 30
    assert 0.0 <= analysis.labelled_share() <= 1.0
    ranking = analysis.concept_ranking()
    assert ranking == sorted(ranking, key=lambda kv: -kv[1])


def test_dashboard_is_self_contained(analysis: Analysis, tmp_path) -> None:
    path = render_dashboard(analysis, tmp_path / "d.html")
    page = path.read_text(encoding="utf-8")
    assert "<script src" not in page and "http://" not in page and "https://" not in page
    data = json.loads(re.search(r"const D = (\{.*?\});\n", page, re.S).group(1))
    assert len(data["episodes"]) == analysis.rollout.n_episodes
    ep0 = data["episodes"][0]
    n0 = int((analysis.rollout.episode_ids == 0).sum())
    assert len(ep0["margin"]) == n0 and len(ep0["actions"]) == n0
    for c in data["concepts"]:
        assert len(ep0["concepts"][c]) == n0
    # concepts shown + other + error + rest reconstruct the margin (up to rounding)
    parts = sum(np.array(ep0["concepts"][c]) for c in data["concepts"])
    parts = parts + np.array(ep0["other"]) + np.array(ep0["error"]) + np.array(ep0["rest"])
    np.testing.assert_allclose(parts, ep0["margin"], atol=0.02)
    assert data == json.loads(json.dumps(dashboard_data(analysis)))


def test_report_numbers_come_from_analysis(analysis: Analysis, tmp_path) -> None:
    md = report_markdown(analysis)
    headings = ["## 1. Summary", "## 3. Feature dictionary quality",
                "## 5. Explained decisions", "## 6. Limitations", "## 7. Reproducibility"]
    for heading in headings:
        assert heading in md
    sm = analysis.sae_metrics
    assert f"{sm.explained_variance:.3f}" in md
    assert f"{analysis.attribution.completeness_gap():.1e}" in md
    assert f"{len(analysis.rollout)} steps" in md
    # every table row has the same number of cells as its header
    for block in re.findall(r"((?:^\|.*\n)+)", md, re.M):
        rows = block.strip().splitlines()
        counts = {len(re.split(r"(?<!\\)\|", r.strip()[1:-1])) for r in rows}
        assert len(counts) == 1, block
    html_path = render_report(analysis, tmp_path / "r.html")
    page = html_path.read_text(encoding="utf-8")
    assert page.startswith("<!doctype html>") and "<table>" in page and "<h2>" in page
    assert render_report(analysis, tmp_path / "r.md").read_text(encoding="utf-8") == md


def test_markdown_to_html_handles_escaped_pipes() -> None:
    page = markdown_to_html("| a | b |\n|---|---:|\n| \\|x\\| | 1 |\n")
    assert "<td style=\"text-align:left\">|x|</td>" in page
    assert "<td style=\"text-align:right\">1</td>" in page


def test_cli_demo_writes_outputs(tmp_path, capsys) -> None:
    assert main(["demo", "--out", str(tmp_path), "--episodes", "1"]) == 0
    for name in ["dashboard.html", "report.md", "report.html", "rollout.npz", "sae.pt"]:
        assert (tmp_path / name).stat().st_size > 0
    assert "Done in" in capsys.readouterr().out
