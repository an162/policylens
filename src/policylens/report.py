"""Audit report: a Markdown/HTML record of what was analysed and what was found.

:func:`render_report` turns an :class:`~policylens.pipeline.Analysis` into a
report meant to be read by someone who did not run the analysis (a reviewer,
a supervisor, an assurance team). Every number in it is computed from the
analysis; nothing is typed in by hand. It has seven sections: summary, setup,
feature dictionary quality, concepts, explained decisions, limitations, and
reproducibility.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

import numpy as np

from policylens.concepts import labels_to_markdown, md_cell
from policylens.pipeline import Analysis


def _explained_steps(analysis: Analysis) -> list[tuple[str, int]]:
    """Pick three instructive steps: most confident, least confident, an action switch."""
    m = analysis.attribution.margins
    picks = [("most confident decision", int(np.argmax(m))),
             ("least confident decision", int(np.argmin(np.abs(m))))]
    actions = np.asarray(analysis.rollout.actions)
    same_ep = analysis.rollout.episode_ids[1:] == analysis.rollout.episode_ids[:-1]
    switches = np.flatnonzero((actions[1:] != actions[:-1]) & same_ep) + 1
    if len(switches):
        picks.append(("a step where the action changed", int(switches[len(switches) // 2])))
    return picks


def _decision_md(analysis: Analysis, title: str, i: int) -> str:
    ro, att = analysis.rollout, analysis.attribution
    state = ", ".join(f"{k} = {v[i]:+.3f}" for k, v in ro.state.items())
    rows = sorted(
        ((k, float(v[i])) for k, v in analysis.concept_contrib.items()),
        key=lambda kv: -abs(kv[1]),
    )
    lines = [
        f"**{title.capitalize()}** — episode {int(ro.episode_ids[i])}, step {int(ro.steps[i])}: "
        f"*{analysis.action_name(int(np.asarray(ro.actions)[i]))}*, "
        f"margin {att.margins[i]:+.3f}.",
        "",
        f"State: {state}." if state else "",
        "",
        "| part | contribution |",
        "|---|---:|",
    ]
    lines += [f"| {md_cell(k)} | {v:+.3f} |" for k, v in rows[:4] if abs(v) >= 5e-4]
    lines += [
        f"| SAE reconstruction error | {att.error_contrib[i]:+.3f} |",
        f"| bias / remainder | {att.rest[i]:+.3f} |",
    ]
    return "\n".join(line for line in lines if line is not None)


def report_markdown(analysis: Analysis, title: str = "PolicyLens audit report") -> str:
    """Build the report as a Markdown string."""
    ro, att, sm, meta = analysis.rollout, analysis.attribution, analysis.sae_metrics, analysis.meta
    returns = ro.episode_returns()
    ranking = analysis.concept_ranking()
    top = [c for c, _ in ranking if c != "unlabelled"][:3]
    strong = analysis.strong_labels()
    n05 = sum(lab.strength >= 0.5 for lab in analysis.labels)
    share = analysis.labelled_share()
    feat_total = np.abs(att.feature_contrib).sum(axis=1).mean()
    err_mean = np.abs(att.error_contrib).mean()
    actions, counts = np.unique(np.asarray(ro.actions), return_counts=True)
    action_mix = ", ".join(
        f"{analysis.action_name(a)} {c / len(ro):.0%}" for a, c in zip(actions, counts, strict=True)
    )

    out = [f"# {title}", ""]
    out += ["## 1. Summary", ""]
    out += [
        f"- **Policy:** {meta.get('policy', 'unknown')}; **environment:** {meta.get('env_id', '?')}; "
        f"**layer analysed:** `{analysis.layer}` ({meta.get('layer_width', '?')} units).",
        f"- **Behaviour recorded:** {ro.n_episodes} episodes, {len(ro)} steps, "
        f"mean return {returns.mean():.1f} (min {returns.min():.1f}, max {returns.max():.1f}); "
        f"actions: {action_mix}.",
        f"- **Feature dictionary:** {sm.n_features} sparse-autoencoder features explain "
        f"{sm.explained_variance:.1%} of the layer's activation variance with "
        f"{sm.l0:.1f} active features per step.",
        f"- **Concepts:** {n05} of {len(analysis.labels)} live features correlate with a "
        f"named concept at |r| ≥ 0.5; features labelled at |r| ≥ {analysis.min_label_strength} "
        f"carry {share:.0%} of the total feature contribution to decisions.",
        f"- **What drives decisions:** {', '.join(top) if top else 'no labelled concept'} "
        f"(largest mean contribution to the decision margin).",
        "",
    ]
    out += ["## 2. Setup", ""]
    out += [
        "PolicyLens recorded the activations of the layer at every step, trained a sparse "
        "autoencoder (SAE) on them, named each SAE feature after the environment variable, "
        "magnitude or action it correlates with most, and split every decision's margin "
        "(chosen action's logit minus the mean of the others) into contributions from "
        "the features, the SAE's reconstruction error and a bias/remainder term.",
        "",
        f"SAE settings: {', '.join(f'{k}={v}' for k, v in meta.get('sae_settings', {}).items())}.",
        "",
    ]
    out += ["## 3. Feature dictionary quality", ""]
    out += [
        "| metric | value |",
        "|---|---:|",
        f"| features | {sm.n_features} |",
        f"| explained variance | {sm.explained_variance:.3f} |",
        f"| mean squared error | {sm.mse:.4g} |",
        f"| active features per step (L0) | {sm.l0:.2f} |",
        f"| features never active | {sm.dead_fraction:.0%} |",
        f"| attribution completeness gap (max) | {att.completeness_gap():.1e} |",
        "",
    ]
    out += ["## 4. Concepts", "", "Strongest feature labels:", "",
            labels_to_markdown(analysis.labels, top=12), "",
            "Concepts ranked by mean |contribution| to the decision margin "
            f"(features grouped by label when |r| ≥ {analysis.min_label_strength}):", "",
            "| concept | mean abs. contribution |", "|---|---:|"]
    out += [f"| {md_cell(c)} | {v:.3f} |" for c, v in ranking[:10]]
    out += [
        "",
        f"For comparison, the mean absolute decision margin is {np.abs(att.margins).mean():.3f}, "
        f"the features' mean total absolute contribution {feat_total:.3f}, and the SAE error's "
        f"{err_mean:.3f}.",
        "",
    ]
    out += ["## 5. Explained decisions", ""]
    for name, i in _explained_steps(analysis):
        out += [_decision_md(analysis, name, i), ""]
    out += ["## 6. Limitations", ""]
    out += [
        "- Concept labels are correlations over the recorded episodes, not causal claims; "
        "a feature can correlate with a concept because both follow a third variable.",
        f"- Only {len(strong)} of {len(analysis.labels)} live features reach "
        f"|r| ≥ {analysis.min_label_strength}; weaker labels are pooled as \"unlabelled\".",
        "- Action concepts (\"action=k\") describe *when* a feature fires, not *why*.",
        "- Attribution is exact only when everything after the analysed layer is linear; "
        "otherwise it is a first-order approximation and the remainder term grows. "
        f"Here the largest completeness gap is {att.completeness_gap():.1e} and the mean "
        f"|bias/remainder| is {np.abs(att.rest).mean():.3f}.",
        f"- Findings cover {ro.n_episodes} episodes from seed {meta.get('seed', '?')}; behaviour "
        "outside these states is not covered.",
        "",
    ]
    out += ["## 7. Reproducibility", ""]
    versions = meta.get("versions", {})
    out += [f"- Seed: {meta.get('seed', '?')}."]
    out += [f"- Versions: {', '.join(f'{k} {v}' for k, v in versions.items())}."]
    secs = meta.get("seconds", {})
    if secs:
        out += [f"- Run time (s): {', '.join(f'{k} {v}' for k, v in secs.items())}."]
    out += ["", "*Generated by PolicyLens.*", ""]
    return "\n".join(out)


def _inline(text: str) -> str:
    text = html.escape(text, quote=False)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"<em>\1</em>", text)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", text)


def markdown_to_html(md: str, title: str = "PolicyLens audit report") -> str:
    """Convert the report's Markdown subset (headings, lists, tables, paragraphs) to HTML."""
    body: list[str] = []
    lines = md.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            body.append(f"<h{level}>{_inline(line[level:].strip())}</h{level}>")
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = re.split(r"(?<!\\)\|", lines[i].strip()[1:-1])
                rows.append([c.strip().replace("\\|", "|") for c in cells])
                i += 1
            aligns = ["right" if c.endswith(":") else "left" for c in rows[1]] if len(rows) > 1 else []
            t = ["<table>", "<tr>" + "".join(
                f'<th style="text-align:{aligns[j] if j < len(aligns) else "left"}">{_inline(c)}</th>'
                for j, c in enumerate(rows[0])) + "</tr>"]
            for r in rows[2:]:
                t.append("<tr>" + "".join(
                    f'<td style="text-align:{aligns[j] if j < len(aligns) else "left"}">{_inline(c)}</td>'
                    for j, c in enumerate(r)) + "</tr>")
            body.append("\n".join(t + ["</table>"]))
            continue
        elif line.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(f"<li>{_inline(lines[i][2:])}</li>")
                i += 1
            body.append("<ul>" + "".join(items) + "</ul>")
            continue
        elif line.strip():
            body.append(f"<p>{_inline(line)}</p>")
        i += 1
    style = (
        ":root{--bg:#fff;--ink:#1c1917;--muted:#78716c;--line:#e7e5e4}"
        "@media (prefers-color-scheme:dark){:root{--bg:#1c1917;--ink:#f5f5f4;--muted:#a8a29e;--line:#44403c}}"
        "body{background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,sans-serif;"
        "max-width:860px;margin:0 auto;padding:24px 16px}"
        "h1{font-size:24px}h2{font-size:18px;margin-top:28px;border-bottom:1px solid var(--line);"
        "padding-bottom:4px}table{border-collapse:collapse;margin:8px 0;display:block;overflow-x:auto}"
        "td,th{border-bottom:1px solid var(--line);padding:4px 10px;font-variant-numeric:tabular-nums}"
        "th{color:var(--muted);font-weight:500}code{font-size:13px}"
    )
    return (
        f'<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{html.escape(title)}</title><style>{style}</style></head>"
        f"<body>\n" + "\n".join(body) + "\n</body></html>\n"
    )


def render_report(
    analysis: Analysis,
    path: str | Path,
    title: str = "PolicyLens audit report",
) -> Path:
    """Write the report; ``.html`` paths get HTML, anything else Markdown."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    md = report_markdown(analysis, title=title)
    text = markdown_to_html(md, title=title) if path.suffix.lower() in {".html", ".htm"} else md
    path.write_text(text, encoding="utf-8")
    return path
