"""Build a single-file HTML replay viewer from evaluation.replay_export output.

python -m evaluation.game_viewer --games games.json --out azul_games.html
"""

import argparse
import json

TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Azul: post-trained Qwen3.5-0.8B, typical games</title>
<style>
:root {
  --surface: #fcfcfb; --panel: #ffffff; --ink: #0b0b0b; --ink2: #52514e; --muted: #8a8984; --grid: #e4e3df;
  --accent: #2a78d6; --opp: #eb6834; --good: #1baf7a; --bad: #d6453d;
  --blue: #1f6fd1; --yellow: #f2c12e; --red: #d8412f; --black: #262626; --white: #f3efe6;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--surface); color: var(--ink); font: 14px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width: 1180px; margin: 0 auto; padding: 20px 20px 40px; }
h1 { font-size: 20px; margin: 0 0 4px; font-weight: 650; }
.sub { color: var(--ink2); margin: 0 0 16px; }
.tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
.tab { border: 1px solid var(--grid); background: var(--panel); border-radius: 8px; padding: 8px 12px; cursor: pointer; text-align: left; font: inherit; color: var(--ink); }
.tab small { display: block; color: var(--ink2); }
.tab.on { border-color: var(--accent); box-shadow: inset 0 0 0 1px var(--accent); }
.info { color: var(--ink2); margin: 4px 0 12px; }
.info b { color: var(--ink); font-weight: 600; }
.controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; position: sticky; top: 0; background: var(--surface); padding: 8px 0; z-index: 5; border-bottom: 1px solid var(--grid); }
.controls button, .controls select { font: inherit; border: 1px solid var(--grid); background: var(--panel); border-radius: 6px; padding: 5px 10px; cursor: pointer; color: var(--ink); }
.controls input[type=range] { flex: 1; min-width: 160px; accent-color: var(--accent); }
.controls .pos { min-width: 120px; color: var(--ink2); font-variant-numeric: tabular-nums; }
.card { background: var(--panel); border: 1px solid var(--grid); border-radius: 10px; padding: 12px 14px; margin: 12px 0; }
.movehead { font-size: 16px; font-weight: 600; }
.movehead .who { padding: 1px 8px; border-radius: 10px; color: #fff; font-size: 13px; margin-right: 6px; }
.detail { color: var(--ink2); margin-top: 4px; }
.detail code { background: #f1f0ec; padding: 1px 5px; border-radius: 4px; color: var(--ink); white-space: pre-wrap; }
.badge { display: inline-block; padding: 0 7px; border-radius: 9px; font-size: 12px; font-weight: 600; margin-left: 4px; }
.badge.same { background: #dff3ea; color: #0d6b48; }
.badge.diff { background: #fbe9dd; color: #9a3d10; }
.badge.bad { background: #fadedc; color: #9b1f19; }
.roundnote { margin-top: 6px; color: var(--ink); background: #f4f3ef; border-radius: 6px; padding: 4px 8px; display: inline-block; }
.layout { display: grid; grid-template-columns: 1fr; gap: 12px; }
.sectiontitle { font-size: 12px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); margin: 0 0 6px; }
.tablearea { display: flex; flex-wrap: wrap; gap: 14px; align-items: center; }
.factory { width: 86px; height: 86px; border-radius: 50%; background: #efe9dc; border: 1px solid #ddd5c3; display: grid; grid-template-columns: 28px 28px; grid-auto-rows: 28px; gap: 4px; place-content: center; position: relative; }
.factory .lbl, .center .lbl { position: absolute; top: -9px; left: 50%; transform: translateX(-50%); background: var(--panel); border: 1px solid var(--grid); border-radius: 8px; font-size: 11px; padding: 0 6px; color: var(--ink2); }
.center { position: relative; min-width: 150px; min-height: 86px; border: 1px dashed #cfc8b8; border-radius: 12px; padding: 14px 10px 10px; display: flex; flex-wrap: wrap; gap: 4px; align-content: center; }
.tile { width: 26px; height: 26px; border-radius: 5px; display: inline-flex; align-items: center; justify-content: center; font-size: 11px; font-weight: 700; color: rgba(255,255,255,.85); box-shadow: inset 0 -2px 0 rgba(0,0,0,.18); }
.tile.blue { background: var(--blue); } .tile.yellow { background: var(--yellow); color: rgba(0,0,0,.55); }
.tile.red { background: var(--red); } .tile.black { background: var(--black); }
.tile.white { background: var(--white); color: rgba(0,0,0,.5); box-shadow: inset 0 0 0 1px #cbc5b8, inset 0 -2px 0 rgba(0,0,0,.12); }
.tile.starting_player { background: #6d6c68; color: #fff; border-radius: 50%; }
.tile.pick { outline: 3px solid var(--ink); outline-offset: 1px; }
.tile.dim { opacity: .3; }
.slot { width: 26px; height: 26px; border-radius: 5px; background: #f1efe9; box-shadow: inset 0 0 0 1px #e2ded3; }
.ghost { width: 26px; height: 26px; border-radius: 5px; box-shadow: inset 0 0 0 1px rgba(0,0,0,.06); }
.ghost.blue { background: rgba(31,111,209,.16); } .ghost.yellow { background: rgba(242,193,46,.22); }
.ghost.red { background: rgba(216,65,47,.16); } .ghost.black { background: rgba(38,38,38,.12); } .ghost.white { background: #f6f4ee; }
.boards { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
@media (max-width: 860px) { .boards { grid-template-columns: 1fr; } }
.board { background: var(--panel); border: 1px solid var(--grid); border-radius: 10px; padding: 12px; border-top: 4px solid var(--grid); }
.board.tomove { box-shadow: 0 0 0 2px rgba(42,120,214,.18); }
.bhead { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px; }
.bname { font-weight: 650; }
.bname small { color: var(--ink2); font-weight: 400; margin-left: 6px; }
.bscore { font-size: 26px; font-weight: 700; font-variant-numeric: tabular-nums; }
.bscore small { font-size: 12px; color: var(--ink2); font-weight: 400; }
.grid2 { display: flex; gap: 14px; align-items: flex-start; }
.lines, .wall { display: grid; gap: 3px; }
.lines .row, .wall .row { display: flex; gap: 3px; }
.lines { justify-items: end; }
.lines .row { justify-content: flex-end; padding: 2px; border-radius: 6px; width: max-content; }
.lines .row.dest, .floor.dest { box-shadow: 0 0 0 2px var(--ink); }
.floorwrap { margin-top: 10px; }
.floor { display: flex; gap: 3px; padding: 2px; border-radius: 6px; width: max-content; }
.floor .cell { display: flex; flex-direction: column; align-items: center; gap: 1px; }
.floor .pen { font-size: 10px; color: var(--muted); }
.to-move { font-size: 12px; color: var(--accent); font-weight: 600; }
.chartwrap { display: grid; grid-template-columns: minmax(280px, 520px) 1fr; gap: 16px; align-items: start; }
@media (max-width: 860px) { .chartwrap { grid-template-columns: 1fr; } }
.legend { display: flex; gap: 14px; font-size: 12px; color: var(--ink2); margin-bottom: 4px; }
.legend i { display: inline-block; width: 14px; height: 3px; vertical-align: middle; margin-right: 5px; border-radius: 2px; }
table.rounds { border-collapse: collapse; font-variant-numeric: tabular-nums; font-size: 13px; }
table.rounds th, table.rounds td { padding: 3px 10px; text-align: right; border-bottom: 1px solid var(--grid); }
table.rounds th:first-child, table.rounds td:first-child { text-align: left; }
table.rounds tr.cur td { background: #f4f3ef; }
.notes { color: var(--ink2); font-size: 13px; }
.notes li { margin: 2px 0; }
kbd { border: 1px solid var(--grid); border-bottom-width: 2px; border-radius: 4px; padding: 0 4px; font-size: 12px; background: var(--panel); }
</style>
</head>
<body>
<main>
  <h1>Azul: how post-training changed Qwen3.5-0.8B's play</h1>
  <p class="sub">Five 2-player games from the held-out test seeds, replayed move by move. Each game was chosen because its score is close to the average for its matchup. Games 4 and 5 use the same seed and seat as game 1, so the three model versions start from the same deal (later rounds diverge as play differs).</p>
  <div class="tabs" id="tabs"></div>
  <div class="info" id="info"></div>
  <div class="controls">
    <button id="first" title="Start (Home)">⏮</button>
    <button id="prev" title="Previous move (←)">◀</button>
    <button id="play" title="Play / pause (space)">▶ Play</button>
    <button id="next" title="Next move (→)">▶</button>
    <button id="last" title="End (End)">⏭</button>
    <input type="range" id="slider" min="0" value="0" aria-label="move">
    <span class="pos" id="pos"></span>
    <select id="speed" aria-label="speed"><option value="1600">slow</option><option value="900" selected>normal</option><option value="400">fast</option></select>
  </div>
  <div class="card" id="movecard"></div>
  <div class="layout">
    <div class="card">
      <div class="sectiontitle">Factories and centre (the outlined tiles are the ones taken this move)</div>
      <div class="tablearea" id="tablearea"></div>
    </div>
    <div class="boards" id="boards"></div>
    <div class="card">
      <div class="sectiontitle">Score after each round</div>
      <div class="chartwrap">
        <div><div class="legend" id="legend"></div><svg id="chart" viewBox="0 0 580 220" width="100%" role="img" aria-label="score after each round"></svg></div>
        <div id="roundtable"></div>
      </div>
    </div>
    <div class="card notes">
      <div class="sectiontitle">How to read this</div>
      <ul>
        <li>The model writes its move as text, e.g. <code>F2 red 4</code>: take all red tiles from factory F2 and place them on pattern line 4. <code>C</code> is the centre and <code>floor</code> sends the tiles straight to the floor line. The leftover tiles in a factory go to the centre.</li>
        <li>Pattern lines (left) fill from the right. Tiles that don't fit go to the floor (−1 to −3 each). At the end of each round, every full line puts one tile on the wall (right) and scores it. The first player to take from the centre also takes the <span class="tile starting_player" style="width:18px;height:18px;font-size:10px">1</span> token, which costs a floor slot.</li>
        <li>Scores change only at round end. The final score includes the end-game bonuses: +2 per full row, +7 per full column, +10 per colour completed.</li>
        <li>“Teacher would play” is the depth-3 search agent that the model was distilled from, asked about the same position. The model may disagree with it and still win; RL trained it on points, not on agreement.</li>
        <li>The base model never writes a legal move. Each of its moves here is a random legal move substituted by the evaluator, which is why it scores 0.</li>
        <li>Keys: <kbd>←</kbd> <kbd>→</kbd> step, <kbd>space</kbd> play/pause, <kbd>Home</kbd>/<kbd>End</kbd>.</li>
      </ul>
    </div>
  </div>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
const GAMES = JSON.parse(document.getElementById("data").textContent);
const COLORS = ["blue", "yellow", "red", "black", "white"];
const LETTER = {blue: "B", yellow: "Y", red: "R", black: "K", white: "W", starting_player: "1"};
const SRC = ["C", "F1", "F2", "F3", "F4", "F5"];
const PEN = [-1, -1, -2, -2, -2, -3, -3];
const SERIES = {model: "#2a78d6", opp: "#eb6834"};
let gi = 0, step = 0, timer = null;

const $ = id => document.getElementById(id);
const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html !== undefined) e.innerHTML = html; return e; };
const tile = (c, extra) => { const t = el("div", "tile " + c + (extra ? " " + extra : ""), LETTER[c]); t.title = c === "starting_player" ? "first-player token" : c; return t; };
const esc = s => String(s).replace(/[&<>]/g, ch => ({"&": "&amp;", "<": "&lt;", ">": "&gt;"}[ch]));
const wallColor = (r, c) => COLORS[((c - r) % 5 + 5) % 5];

function decode(m) {
  const a = m.action, src = Math.floor(a / 30), color = COLORS[Math.floor((a % 30) / 6)], target = a % 6;
  const o = m.obs, taken = src === 0 ? o.center[color] : o.factories[src - 1][color];
  const token = src === 0 && o.first_player_marker === "center";
  let placed = 0, overflow = taken;
  if (target < 5) {
    const line = o.boards[m.mover].pattern_lines[target];
    placed = Math.min(taken, target + 1 - line.count); overflow = taken - placed;
  }
  return {src, color, target, taken, token, placed, overflow};
}

function roundScores(g) {
  const pts = [[0, 0]]; let r = 1;
  for (const m of g.moves) if (m.obs.round_number > r) { pts.push(m.obs.boards.map(b => b.score)); r = m.obs.round_number; }
  pts.push(g.final.boards.map(b => b.score));
  return pts;
}

function tabs() {
  const box = $("tabs"); box.innerHTML = "";
  GAMES.forEach((g, i) => {
    const s = g.model_seat, own = g.scores[s], opp = g.scores[1 - s];
    const res = g.winners.length === 2 ? "draw" : g.winners[0] === s ? "model wins" : "model loses";
    const b = el("button", "tab" + (i === gi ? " on" : ""), `${i + 1}. ${esc(g.title)}<small>${esc(g.names[s])} ${own} – ${opp} ${esc(g.names[1 - s])} · ${res}</small>`);
    b.onclick = () => { stop(); gi = i; step = 0; tabs(); render(); };
    box.appendChild(b);
  });
}

function info(g) {
  const s = g.model_seat, ms = g.moves.filter(m => m.mover === s);
  const ok = ms.filter(m => !m.illegal), agree = ok.filter(m => m.move === m.teacher).length, bad = ms.length - ok.length;
  $("info").innerHTML = `Test seed <b>${g.seed}</b> · ${esc(g.names[0])} moves first (seat 1) · ${g.moves.length} moves in total, ${ms.length} by the model · ` +
    (ok.length ? `same move as the teacher in <b>${agree}/${ok.length}</b> positions` : "no move to compare with the teacher") + (bad ? ` · <b>${bad}/${ms.length}</b> model outputs were not legal moves` : " · every model output was a legal move");
}

function moveCard(g) {
  const box = $("movecard"), n = g.moves.length, s = g.model_seat;
  if (step >= n) {
    const own = g.scores[s], opp = g.scores[1 - s];
    const res = g.winners.length === 2 ? "Draw" : g.winners[0] === s ? `${esc(g.names[s])} wins` : `${esc(g.names[1 - s])} wins`;
    box.innerHTML = `<div class="movehead">Game over: ${res}, ${own} – ${opp}</div><div class="detail">Final scores include the end-game bonuses for full rows, full columns and completed colours.</div>`;
    return;
  }
  const m = g.moves[step], d = decode(m), who = g.names[m.mover], isModel = m.mover === s;
  const dest = d.target === 5 ? "the floor" : `pattern line ${d.target + 1}`;
  let text = `<div class="movehead"><span class="who" style="background:${isModel ? SERIES.model : SERIES.opp}">${esc(who)}</span>` +
    `takes ${d.taken} ${d.color} from ${d.src === 0 ? "the centre" : "factory " + SRC[d.src]} → ${dest}</div><div class="detail">`;
  const bits = [];
  if (d.target < 5 && d.overflow > 0) bits.push(`${d.overflow} overflow${d.overflow > 1 ? "" : "s"} to the floor`);
  if (d.token) bits.push("takes the first-player token (−1 slot on the floor)");
  bits.push(`${m.n_legal} legal moves in this position`);
  text += bits.join(" · ") + "</div>";
  if (isModel) {
    const raw = m.raw == null ? "" : m.raw.trim().replace(/\n/g, "⏎");
    if (m.illegal) {
      text += `<div class="detail">Model wrote <code>${esc(raw)}</code><span class="badge bad">not a legal move</span>, so the evaluator played a random legal move: <code>${m.move}</code></div>`;
    } else {
      text += `<div class="detail">Model wrote <code>${esc(raw)}</code>`;
      text += m.move === m.teacher ? ` · teacher would play the same<span class="badge same">same</span>` :
        ` · teacher would play <code>${m.teacher}</code><span class="badge diff">different</span>`;
      text += "</div>";
    }
  }
  const nextObs = step + 1 < n ? g.moves[step + 1].obs : g.final;
  if (nextObs.round_number !== m.obs.round_number || step + 1 === n) {
    const before = m.obs.boards.map(b => b.score), after = nextObs.boards.map(b => b.score);
    const delta = [0, 1].map(p => { const x = after[p] - before[p]; return `${esc(g.names[p])} ${x >= 0 ? "+" : ""}${x}`; }).join(", ");
    text += `<div class="roundnote">This move empties the table and ends round ${m.obs.round_number}${step + 1 === n ? " and the game" : ""}. Scoring: ${delta}${step + 1 === n ? " (including end-game bonuses)" : ""}.</div>`;
  }
  box.innerHTML = text;
}

function tableArea(obs, d) {
  const box = $("tablearea"); box.innerHTML = "";
  const c = el("div", "center"); c.appendChild(el("span", "lbl", "C centre"));
  if (obs.first_player_marker === "center") c.appendChild(tile("starting_player", d && d.src === 0 ? "pick" : ""));
  let any = false;
  COLORS.forEach(col => { for (let k = 0; k < obs.center[col]; k++) { any = true; c.appendChild(tile(col, d && d.src === 0 ? (col === d.color ? "pick" : "dim") : "")); } });
  if (!any && obs.first_player_marker !== "center") c.appendChild(el("span", "", '<span style="color:var(--muted);font-size:12px">empty</span>'));
  obs.factories.forEach((f, i) => {
    const fe = el("div", "factory"); fe.appendChild(el("span", "lbl", "F" + (i + 1)));
    COLORS.forEach(col => { for (let k = 0; k < f[col]; k++) fe.appendChild(tile(col, d && d.src === i + 1 ? (col === d.color ? "pick" : "dim") : "")); });
    box.appendChild(fe);
  });
  box.appendChild(c);
}

function boards(g, obs, m, d) {
  const box = $("boards"); box.innerHTML = "";
  obs.boards.forEach((b, p) => {
    const isModel = p === g.model_seat, mover = m && m.mover === p;
    const card = el("div", "board" + (mover ? " tomove" : ""));
    card.style.borderTopColor = isModel ? SERIES.model : SERIES.opp;
    const head = el("div", "bhead");
    head.appendChild(el("div", "bname", `${esc(g.names[p])}<small>seat ${p + 1}${obs.first_player_marker === p ? " · holds first-player token" : ""}</small>${mover ? '<div class="to-move">to move</div>' : ""}`));
    head.appendChild(el("div", "bscore", `${b.score} <small>pts</small>`));
    card.appendChild(head);
    const g2 = el("div", "grid2"), lines = el("div", "lines"), wall = el("div", "wall");
    b.pattern_lines.forEach((pl, r) => {
      const row = el("div", "row" + (mover && d.target === r ? " dest" : ""));
      for (let j = 0; j <= r; j++) row.appendChild(j >= r + 1 - pl.count ? tile(pl.color) : el("div", "slot"));
      lines.appendChild(row);
    });
    b.wall.forEach((wr, r) => {
      const row = el("div", "row");
      wr.forEach((cell, c) => row.appendChild(cell ? tile(cell) : el("div", "ghost " + wallColor(r, c))));
      wall.appendChild(row);
    });
    g2.appendChild(lines); g2.appendChild(wall); card.appendChild(g2);
    const fw = el("div", "floorwrap"), fl = el("div", "floor" + (mover && d.target === 5 ? " dest" : ""));
    for (let k = 0; k < 7; k++) {
      const cell = el("div", "cell");
      cell.appendChild(k < b.floor.length ? tile(b.floor[k]) : el("div", "slot"));
      cell.appendChild(el("span", "pen", PEN[k]));
      fl.appendChild(cell);
    }
    fw.appendChild(el("div", "sectiontitle", "floor line"));
    fw.appendChild(fl); card.appendChild(fw);
    box.appendChild(card);
  });
}

function chart(g, curRound) {
  const pts = roundScores(g), svg = $("chart"), W = 580, H = 220, L = 40, R = 170, T = 12, B = 30;
  const maxY = Math.max(10, ...pts.flat()), yMax = Math.ceil(maxY / 10) * 10;
  const x = i => L + (W - L - R) * i / (pts.length - 1), y = v => T + (H - T - B) * (1 - v / yMax);
  let s = "";
  for (let v = 0; v <= yMax; v += yMax > 60 ? 20 : 10) s += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="#e4e3df"/><text x="${L - 6}" y="${y(v) + 4}" text-anchor="end" font-size="11" fill="#52514e">${v}</text>`;
  pts.forEach((_, i) => s += `<text x="${x(i)}" y="${H - 10}" text-anchor="middle" font-size="11" fill="#52514e">${i === 0 ? "start" : "R" + i}</text>`);
  if (curRound !== null) s += `<line x1="${x(curRound)}" x2="${x(curRound)}" y1="${T}" y2="${H - B}" stroke="#a3a29c" stroke-dasharray="3 3"/>`;
  const order = [g.model_seat, 1 - g.model_seat];
  order.forEach(p => {
    const col = p === g.model_seat ? SERIES.model : SERIES.opp;
    s += `<polyline fill="none" stroke="${col}" stroke-width="2" points="${pts.map((v, i) => x(i) + "," + y(v[p])).join(" ")}"/>`;
    pts.forEach((v, i) => s += `<circle cx="${x(i)}" cy="${y(v[p])}" r="4" fill="${col}" stroke="#fff" stroke-width="2"><title>${esc(g.names[p])}, ${i === 0 ? "start" : "after round " + i + (i === pts.length - 1 ? " + bonuses" : "")}: ${v[p]}</title></circle>`);
  });
  const last = pts[pts.length - 1], ly = order.map(p => y(last[p]));
  if (Math.abs(ly[0] - ly[1]) < 14) { const mid = (ly[0] + ly[1]) / 2, up = ly[0] <= ly[1] ? -1 : 1; ly[0] = mid + up * 7; ly[1] = mid - up * 7; }
  order.forEach((p, k) => s += `<text x="${x(pts.length - 1) + 8}" y="${ly[k] + 4}" font-size="11" fill="#0b0b0b">${esc(g.names[p])} ${last[p]}</text>`);
  svg.innerHTML = s;
  $("legend").innerHTML = order.map(p => `<span><i style="background:${p === g.model_seat ? SERIES.model : SERIES.opp}"></i>${esc(g.names[p])}</span>`).join("");
  let t = `<table class="rounds"><tr><th></th><th>${esc(g.names[order[0]])}</th><th>${esc(g.names[order[1]])}</th></tr>`;
  pts.forEach((v, i) => { if (i) t += `<tr class="${i === curRound ? "cur" : ""}"><td>after round ${i}${i === pts.length - 1 ? " + bonuses" : ""}</td><td>${v[order[0]]}</td><td>${v[order[1]]}</td></tr>`; });
  $("roundtable").innerHTML = t + "</table>";
}

function render() {
  const g = GAMES[gi], n = g.moves.length;
  step = Math.max(0, Math.min(n, step));
  const m = step < n ? g.moves[step] : null, obs = m ? m.obs : g.final, d = m ? decode(m) : null;
  $("slider").max = n; $("slider").value = step;
  $("pos").textContent = m ? `move ${step + 1} / ${n} · round ${obs.round_number}` : `end · ${n} moves`;
  info(g); moveCard(g); tableArea(obs, d); boards(g, obs, m, d);
  chart(g, m ? obs.round_number - 1 : roundScores(g).length - 1);
}

function stop() { if (timer) { clearInterval(timer); timer = null; } $("play").textContent = "▶ Play"; }
function play() {
  if (timer) return stop();
  if (step >= GAMES[gi].moves.length) step = 0;
  $("play").textContent = "⏸ Pause";
  timer = setInterval(() => { if (step >= GAMES[gi].moves.length) return stop(); step++; render(); }, +$("speed").value);
}
$("first").onclick = () => { stop(); step = 0; render(); };
$("prev").onclick = () => { stop(); step--; render(); };
$("next").onclick = () => { stop(); step++; render(); };
$("last").onclick = () => { stop(); step = GAMES[gi].moves.length; render(); };
$("play").onclick = play;
$("speed").onchange = () => { if (timer) { stop(); play(); } };
$("slider").oninput = e => { stop(); step = +e.target.value; render(); };
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if (e.key === "ArrowRight") { stop(); step++; render(); }
  else if (e.key === "ArrowLeft") { stop(); step--; render(); }
  else if (e.key === " ") { e.preventDefault(); play(); }
  else if (e.key === "Home") { stop(); step = 0; render(); }
  else if (e.key === "End") { stop(); step = GAMES[gi].moves.length; render(); }
});
const hp = new URLSearchParams(location.hash.slice(1));  // e.g. #g=2&s=14 (1-based game, 0-based move)
if (hp.has("g")) gi = Math.max(0, Math.min(GAMES.length - 1, +hp.get("g") - 1));
if (hp.has("s")) step = +hp.get("s");
tabs(); render();
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    data = json.dumps(json.load(open(args.games)), separators=(",", ":")).replace("</", "<\\/")
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(TEMPLATE.replace("__DATA__", data))


if __name__ == "__main__":
    main()
