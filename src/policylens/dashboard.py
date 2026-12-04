"""A single-file HTML dashboard: episode replay with concept timelines.

:func:`render_dashboard` writes one self-contained ``.html`` file (inline CSS,
JavaScript and data, no network access) that you can open in any browser or
attach to an email. It shows, for each recorded episode:

* a replay of the environment (CartPole is drawn when the state has
  ``cart_position`` and ``pole_angle``, the highway demo when it has
  ``lane_index`` and ``gap_ahead``; other environments show their state
  variables as numbers),
* a timeline of how much each concept pushed the decision at every step,
* the explanation of the selected step: chosen action, decision margin and
  the concept contributions that add up to it.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import numpy as np

from policylens.pipeline import Analysis


def _r(a: np.ndarray, nd: int = 3) -> list[float]:
    return [round(float(x), nd) for x in np.asarray(a).ravel()]


def dashboard_data(analysis: Analysis, top_concepts: int = 6) -> dict[str, Any]:
    """The JSON payload embedded in the dashboard (useful for tests and tools)."""
    ro, att = analysis.rollout, analysis.attribution
    ranking = [c for c, _ in analysis.concept_ranking() if c != "unlabelled"]
    shown = ranking[:top_concepts]
    other = np.zeros(len(ro))
    for name, values in analysis.concept_contrib.items():
        if name not in shown:
            other += values
    episodes = []
    for ep in np.unique(ro.episode_ids):
        m = ro.episode_ids == ep
        episodes.append(
            {
                "id": int(ep),
                "return": float(ro.rewards[m].sum()),
                "actions": [int(a) for a in np.asarray(ro.actions)[m]],
                "margin": _r(att.margins[m]),
                "concepts": {c: _r(analysis.concept_contrib[c][m]) for c in shown},
                "other": _r(other[m]),
                "error": _r(att.error_contrib[m]),
                "rest": _r(att.rest[m]),
                "state": {k: _r(v[m]) for k, v in ro.state.items()},
            }
        )
    return {
        "meta": analysis.meta,
        "layer": analysis.layer,
        "concepts": shown,
        "actionNames": {str(k): v for k, v in analysis.action_names.items()},
        "sae": analysis.sae_metrics.as_dict(),
        "nLive": len(analysis.labels),
        "nStrong": sum(lab.strength >= 0.5 for lab in analysis.labels),
        "labels": [
            {
                "feature": lab.feature,
                "concept": lab.concept,
                "r": round(lab.correlation, 3),
                "freq": round(lab.frequency, 3),
            }
            for lab in analysis.labels[:20]
        ],
        "ranking": [[c, round(v, 4)] for c, v in analysis.concept_ranking()],
        "episodes": episodes,
    }


def render_dashboard(
    analysis: Analysis,
    path: str | Path,
    title: str = "PolicyLens dashboard",
    top_concepts: int = 6,
) -> Path:
    """Write the dashboard HTML file and return its path."""
    data = dashboard_data(analysis, top_concepts=top_concepts)
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    page = _TEMPLATE.replace("__TITLE__", html.escape(title)).replace("__DATA__", payload)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path


_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#fafaf9;--panel:#fff;--ink:#1c1917;--muted:#78716c;--line:#e7e5e4;--accent:#2563eb;
--c0:#2563eb;--c1:#dc2626;--c2:#059669;--c3:#d97706;--c4:#7c3aed;--c5:#db2777;--other:#a8a29e}
@media (prefers-color-scheme:dark){:root{--bg:#1c1917;--panel:#292524;--ink:#f5f5f4;--muted:#a8a29e;
--line:#44403c;--accent:#60a5fa;--c0:#60a5fa;--c1:#f87171;--c2:#34d399;--c3:#fbbf24;--c4:#a78bfa;--c5:#f472b6;--other:#78716c}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:1100px;margin:0 auto;padding:20px 16px 40px}
h1{font-size:20px;margin:0 0 4px}h2{font-size:15px;margin:0 0 10px}
.sub{color:var(--muted);margin:0 0 16px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media (max-width:800px){.grid{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px}
.full{grid-column:1/-1}
.stats{display:flex;flex-wrap:wrap;gap:10px;margin-bottom:16px}
.stat{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px 14px;min-width:140px}
.stat b{display:block;font-size:18px}.stat span{color:var(--muted);font-size:12px}
.controls{display:flex;flex-wrap:wrap;align-items:center;gap:10px;margin-bottom:10px}
button,select{font:inherit;color:var(--ink);background:var(--panel);border:1px solid var(--line);
border-radius:6px;padding:4px 10px;cursor:pointer}
input[type=range]{flex:1;min-width:160px}
canvas{width:100%;display:block}
.bars div{display:grid;grid-template-columns:190px 1fr 60px;gap:8px;align-items:center;margin:3px 0}
@media (max-width:520px){.bars div{grid-template-columns:minmax(0,1.2fr) 1fr 48px}}
.bar{height:12px;position:relative;background:transparent}
.bar i{position:absolute;top:0;height:12px;border-radius:2px}
.bar:before{content:"";position:absolute;left:50%;top:-2px;bottom:-2px;border-left:1px solid var(--line)}
.num{text-align:right;font-variant-numeric:tabular-nums}
table{border-collapse:collapse;width:100%}td,th{padding:4px 6px;border-bottom:1px solid var(--line);text-align:left}
th{color:var(--muted);font-weight:500}td.num,th.num{text-align:right}
.legend{display:flex;flex-wrap:wrap;gap:10px;font-size:12px;color:var(--muted);margin-top:6px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:-1px}
.muted{color:var(--muted)}
</style>
</head>
<body>
<main>
<h1>__TITLE__</h1>
<p class="sub" id="subtitle"></p>
<div class="stats" id="stats"></div>
<div class="grid">
  <section class="card full">
    <div class="controls">
      <label>Episode <select id="ep"></select></label>
      <button id="play">Play</button>
      <input type="range" id="step" min="0" value="0">
      <span id="stepLabel" class="muted"></span>
    </div>
    <canvas id="timeline" height="200"></canvas>
    <div class="legend" id="legend"></div>
  </section>
  <section class="card"><h2>Replay</h2><canvas id="scene" height="220"></canvas><div id="stateTable"></div></section>
  <section class="card"><h2>Why this action?</h2><div id="why"></div><div class="bars" id="bars"></div>
    <p class="muted" style="font-size:12px;margin-top:10px">Bars show how much each concept pushed the chosen action's
    logit margin (chosen minus the other actions' mean). Concepts, SAE error and bias add up to the margin.</p></section>
  <section class="card"><h2>Concepts by influence</h2><table id="ranking"></table></section>
  <section class="card"><h2>Strongest feature labels</h2><table id="labels"></table></section>
</div>
</main>
<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const colors = () => D.concepts.map((_, i) => css('--c' + (i % 6)));
const fmt = (x, d=2) => (x >= 0 ? '+' : '') + x.toFixed(d);
const actName = a => D.actionNames[a] || ('action ' + a);
let ep = 0, step = 0, timer = null;

$('subtitle').textContent = `${D.meta.env_id} · ${D.meta.policy} · layer ${D.layer} · ${D.meta.n_episodes} episodes, ${D.meta.n_steps} steps`;
const stat = (v, l) => `<div class="stat"><b>${v}</b><span>${l}</span></div>`;
$('stats').innerHTML = stat((D.sae.explained_variance*100).toFixed(1)+'%', 'SAE explained variance')
  + stat(D.sae.l0.toFixed(1), 'active features per step')
  + stat(D.sae.n_features, 'SAE features')
  + stat(`${D.nStrong} / ${D.nLive}`, 'live features with |r| ≥ 0.5');
D.episodes.forEach((e, i) => { const o = document.createElement('option'); o.value = i;
  o.textContent = `#${e.id} (return ${+e.return.toFixed(1)})`; $('ep').appendChild(o); });
$('ranking').innerHTML = '<tr><th>concept</th><th class="num">mean |contribution|</th></tr>' +
  D.ranking.slice(0, 10).map(([c, v]) => `<tr><td>${c}</td><td class="num">${v.toFixed(3)}</td></tr>`).join('');
$('labels').innerHTML = '<tr><th class="num">feature</th><th>concept</th><th class="num">r</th><th class="num">active</th></tr>' +
  D.labels.slice(0, 10).map(l => `<tr><td class="num">${l.feature}</td><td>${l.concept}</td><td class="num">${fmt(l.r)}</td><td class="num">${(l.freq*100).toFixed(0)}%</td></tr>`).join('');

function sizeCanvas(c) { const r = window.devicePixelRatio || 1; const w = c.clientWidth, h = +c.getAttribute('height');
  c.width = w * r; c.height = h * r; c.style.height = h + 'px'; const g = c.getContext('2d'); g.setTransform(r,0,0,r,0,0); return [g, w, h]; }

const WIN = 120;
function windowStart(n) { return Math.max(0, Math.min(n - WIN, step - WIN / 2)); }
function drawTimeline() {
  // Stacked bars of concept contributions for a window of steps around the cursor:
  // positive contributions stack upwards, negative ones downwards.
  const E = D.episodes[ep], c = $('timeline'), [g, w, h] = sizeCanvas(c), n = E.margin.length, cols = colors();
  const s0 = windowStart(n), s1 = Math.min(n, s0 + WIN), m = s1 - s0;
  let hiUp = 1e-6, hiDn = 0;
  for (let i = 0; i < n; i++) { let up = 0, dn = 0;
    D.concepts.forEach(k => { const v = E.concepts[k][i]; v > 0 ? up += v : dn -= v; });
    hiUp = Math.max(hiUp, up); hiDn = Math.max(hiDn, dn); }
  hiDn = Math.max(hiDn, 0.1 * hiUp);
  const pad = 6, bw = (w - 2*pad) / m, sc = (h - 2*pad - 12) / (hiUp + hiDn), y0 = pad + hiUp * sc;
  for (let i = s0; i < s1; i++) { let up = 0, dn = 0; const x = pad + (i - s0) * bw;
    D.concepts.forEach((k, j) => { const v = E.concepts[k][i]; g.fillStyle = cols[j];
      if (v > 0) { g.fillRect(x, y0 - (up + v) * sc, Math.max(bw - 1, 1), v * sc); up += v; }
      else if (v < 0) { g.fillRect(x, y0 + dn * sc, Math.max(bw - 1, 1), -v * sc); dn -= v; } }); }
  g.strokeStyle = css('--line'); g.lineWidth = 1; g.beginPath(); g.moveTo(pad, y0); g.lineTo(w - pad, y0); g.stroke();
  const xc = pad + (step - s0 + 0.5) * bw; g.strokeStyle = css('--ink'); g.globalAlpha = .6;
  g.beginPath(); g.moveTo(xc, 0); g.lineTo(xc, h); g.stroke(); g.globalAlpha = 1;
  g.fillStyle = css('--muted'); g.font = '11px system-ui'; g.fillText(`steps ${s0}–${s1 - 1}`, pad, h - 4);
  $('legend').innerHTML = D.concepts.map((k, j) => `<span><i style="background:${cols[j]}"></i>${k}</span>`).join('')
    + '<span>· bars above the line push towards the chosen action</span>';
}

function drawRoad(g, w, h, S, E) {
  const nL = Math.max(4, Math.max(...S.lane_index) + 1), top = 34, lh = (h - top - 14) / nL, ex = w * 0.22, sx = (w - ex - 30) / 100;
  g.strokeStyle = css('--line'); g.lineWidth = 1;
  for (let i = 0; i <= nL; i++) { g.setLineDash(i === 0 || i === nL ? [] : [10, 10]); g.beginPath();
    g.moveTo(0, top + i * lh); g.lineTo(w, top + i * lh); g.stroke(); }
  g.setLineDash([]);
  const lane = S.lane_index[step], y = top + lane * lh + lh / 2, cw = 34, ch = Math.min(lh * 0.55, 18);
  const side = (k, d) => { if (S[k] && S[k][step] > 0.5 && lane + d >= 0 && lane + d < nL) {
    g.fillStyle = css('--c2'); g.globalAlpha = .18; g.fillRect(ex - 40, top + (lane + d) * lh + 2, 120, lh - 4); g.globalAlpha = 1; } };
  side('left_lane_free', -1); side('right_lane_free', 1);
  const gap = S.gap_ahead[step];
  if (gap < 99.5) { g.fillStyle = css('--muted'); g.fillRect(ex + cw / 2 + gap * sx, y - ch / 2, cw, ch); }
  g.fillStyle = S.crashed && S.crashed[step] > 0.5 ? css('--c1') : css('--accent'); g.fillRect(ex - cw / 2, y - ch / 2, cw, ch);
  g.fillStyle = css('--ink'); g.font = '600 13px system-ui';
  g.fillText(`${actName(E.actions[step])} · ${S.ego_speed[step].toFixed(1)} m/s · gap ${gap < 99.5 ? gap.toFixed(1) + ' m' : 'clear'}`, 10, 20);
}

function drawScene() {
  const E = D.episodes[ep], c = $('scene'), [g, w, h] = sizeCanvas(c), S = E.state;
  const keys = Object.keys(S);
  $('stateTable').innerHTML = '<table>' + keys.map(k => `<tr><td>${k}</td><td class="num">${fmt(S[k][step], 3)}</td></tr>`).join('') + '</table>';
  if ('lane_index' in S && 'gap_ahead' in S) { drawRoad(g, w, h, S, E); return; }
  if (!('cart_position' in S && 'pole_angle' in S)) { g.fillStyle = css('--muted'); g.font = '13px system-ui';
    g.fillText('No renderer for this environment; state values below.', 10, 24); return; }
  const xpos = S.cart_position[step], th = S.pole_angle[step], ground = h - 40, sx = w / 5.2;
  const cx = w / 2 + xpos * sx;
  g.strokeStyle = css('--line'); g.lineWidth = 2; g.beginPath(); g.moveTo(0, ground); g.lineTo(w, ground); g.stroke();
  [-2.4, 2.4].forEach(b => { g.strokeStyle = css('--c1'); g.setLineDash([4, 4]); g.beginPath();
    g.moveTo(w/2 + b*sx, ground - 70); g.lineTo(w/2 + b*sx, ground + 10); g.stroke(); g.setLineDash([]); });
  g.fillStyle = css('--ink'); g.fillRect(cx - 28, ground - 22, 56, 22);
  const L = 120; g.strokeStyle = css('--c3'); g.lineWidth = 8; g.lineCap = 'round'; g.beginPath();
  g.moveTo(cx, ground - 22); g.lineTo(cx + L * Math.sin(th), ground - 22 - L * Math.cos(th)); g.stroke();
  const a = E.actions[step]; g.fillStyle = css('--accent'); g.font = '600 13px system-ui';
  g.fillText((a === 0 ? '◀ ' : '') + actName(a) + (a === 1 ? ' ▶' : ''), 10, 20);
}

function drawWhy() {
  const E = D.episodes[ep], cols = colors();
  const items = D.concepts.map((k, j) => [k, E.concepts[k][step], cols[j]]);
  items.push(['other concepts', E.other[step], css('--other')], ['SAE error', E.error[step], css('--other')], ['bias', E.rest[step], css('--other')]);
  const m = Math.max(...items.map(t => Math.abs(t[1])), 1e-6);
  $('why').innerHTML = `<p>Step <b>${step}</b>: <b>${actName(E.actions[step])}</b>, margin <b>${fmt(E.margin[step])}</b></p>`;
  $('bars').innerHTML = items.map(([k, v, col]) => { const wpc = 50 * Math.abs(v) / m;
    const left = v >= 0 ? 50 : 50 - wpc;
    return `<div><span>${k}</span><span class="bar"><i style="left:${left}%;width:${wpc}%;background:${col}"></i></span><span class="num">${fmt(v)}</span></div>`; }).join('');
}

function render() { const n = D.episodes[ep].margin.length; $('step').max = n - 1; $('step').value = step;
  $('stepLabel').textContent = `step ${step} / ${n - 1}`; drawTimeline(); drawScene(); drawWhy(); }
$('ep').onchange = e => { ep = +e.target.value; step = 0; render(); };
$('step').oninput = e => { step = +e.target.value; render(); };
$('play').onclick = () => { if (timer) { clearInterval(timer); timer = null; $('play').textContent = 'Play'; return; }
  $('play').textContent = 'Pause'; timer = setInterval(() => { const n = D.episodes[ep].margin.length;
    step = (step + 1) % n; render(); }, 40); };
$('timeline').onclick = e => { const r = e.target.getBoundingClientRect(), n = D.episodes[ep].margin.length;
  const s0 = windowStart(n), m = Math.min(n, s0 + WIN) - s0;
  step = Math.max(0, Math.min(n - 1, s0 + Math.floor((e.clientX - r.left - 6) / (r.width - 12) * m))); render(); };
window.onresize = render;
render();
</script>
</body>
</html>
"""
