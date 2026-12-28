//Lab tab: tiles, eval graph, biggest swings; renders the payload and syncs its own board
import {esc, moveLabel, orientation} from "./play.js";
import {thinkingHtml} from "./thinking.js";

const $ = (id) => document.getElementById(id);
const pawns = (cp) => (cp > 0 ? "+" : "") + (cp / 100).toFixed(1);
const W = 600, H = 170, MID = H / 2, CLAMP = 1000;

const VALUE = {p: 1, n: 3, b: 3, r: 5, q: 9};
//White minus Black, read off the position so promotions and FEN starts count
const material = (fen) => [...fen.split(" ")[0]].reduce((s, c) => s + (VALUE[c.toLowerCase()] || 0) * (c === c.toLowerCase() ? -1 : 1), 0);

let latest = null, busy = false, again = false, idle = Promise.resolve();
export const whenIdle = () => idle;

function graph(st, cur) {
  const cps = [st.start_eval_cp, ...st.plies.map((p) => p.eval_cp_after)];
  const x = (k) => (cps.length === 1 ? W / 2 : 8 + (k / (cps.length - 1)) * (W - 16));
  const y = (cp) => MID - (Math.max(-CLAMP, Math.min(CLAMP, cp)) / CLAMP) * (MID - 6);
  const pts = cps.map((cp, k) => [x(k), y(cp)]);
  const line = cps.length === 1 ? `8,${pts[0][1]} ${W - 8},${pts[0][1]}` : pts.map((p) => p.join(",")).join(" ");
  const top = st.swings[0];
  //click targets are full-height strips split halfway between points, so they never overlap
  const edge = (k) => (k <= 0 ? 0 : k >= cps.length ? W : (x(k - 1) + x(k)) / 2);
  const strips = pts.map((p, k) => `<rect class="pt" data-ply="${k - 1}" x="${edge(k)}" y="0" width="${edge(k + 1) - edge(k)}" height="${H}"/>`).join("");
  const mark = top ? `<circle cx="${pts[top.ply + 1][0]}" cy="${pts[top.ply + 1][1]}" r="5" class="swing"/>` : "";
  const here = `<circle cx="${pts[cur + 1][0]}" cy="${pts[cur + 1][1]}" r="4" class="here"/>`;
  return `<svg viewBox="0 0 ${W} ${H}"><rect class="white-side" x="0" y="0" width="${W}" height="${MID}"/><line class="zero" x1="0" y1="${MID}" x2="${W}" y2="${MID}"/>
    <polyline class="evals" points="${line}"/>${mark}${here}${strips}</svg>`;
}

//whose thinking to speak of: the last search's engine, else the one playing
function botName(app, t) {
  const st = app.state;
  const id = t ? t.engine_id : st.human_color === "w" || st.turn === "b" ? st.engine_black_id : st.engine_white_id;
  return (app.engines.find((e) => e.id === id) || {label: id}).label;
}

//its own element, so that polling it doesn't redraw the rest of the tab
export function paintThinking(app) {
  const el = $("lab-think"), st = app.state;
  if (!el) return;
  el.hidden = st.mode === "human_vs_human";
  //while a bot moves, only a search of this very position counts
  const current = app.thought && app.thought.ply === st.plies.length;
  const waiting = !!app.thinking && !current;
  const t = waiting ? null : app.thought;
  const who = waiting ? botName({...app, state: {...st, human_color: null}}, null) : botName(app, t);
  const forMove = t && !t.active ? `<div class="note">${t.color === "w" ? "White" : "Black"}, move ${t.move_number}</div>` : "";
  el.innerHTML = forMove + thinkingHtml(t, who, waiting);
}

function paint(app) {
  const st = app.state, cur = app.viewPly === null ? st.plies.length - 1 : app.viewPly;
  const cp = cur < 0 ? st.start_eval_cp : st.plies[cur].eval_cp_after;
  const bot = st.plies.filter((p) => p.think_ms != null).pop();
  const mat = material(cur < 0 ? st.start_fen : st.plies[cur].fen_after);
  const rows = st.swings.filter((s) => s.after_cp !== s.before_cp).map((s) =>
    `<tr data-ply="${s.ply}"><td>${esc(moveLabel(st, s.ply))} ${esc(s.san)}</td><td>${pawns(s.before_cp)} → ${pawns(s.after_cp)}</td></tr>`).join("");
  $("lab-side").innerHTML = `<div id="lab-think" class="card think" aria-label="What the bot is thinking"></div>
    <div class="tiles">
      <div class="card tile"><div class="k">Evaluation</div><div class="v" style="color:var(--${cp > 0 ? "good" : cp < 0 ? "bad" : "text"})">${pawns(cp)}</div></div>
      <div class="card tile"><div class="k">Bot's last move took</div><div class="v">${bot ? (bot.think_ms / 1000).toFixed(1) + "s" : "—"}</div></div>
      <div class="card tile"><div class="k">Material</div><div class="v">${mat === 0 ? "Even" : (mat > 0 ? "White +" : "Black +") + Math.abs(mat)}</div></div>
    </div>
    <div class="card graph"><div class="note" style="margin-bottom:6px">Evaluation over the game (White's view)</div>${graph(st, cur)}</div>
    <div class="card"><div class="note" style="margin-bottom:8px">Biggest swings</div>${rows ? `<table class="swings">${rows}</table>` : `<div class="note">No swings yet.</div>`}</div>
    <div class="note">The graph and the Evaluation tile come from Salmon's hand-written evaluation; the thinking card at the top is the bot's own.</div>`;
  paintThinking(app);
}

async function syncBoard() {
  const {app, board} = latest, st = app.state, o = orientation(app);
  if (board.orientation() !== o) await board.setOrientation(o);
  const i = app.viewPly === null ? st.plies.length - 1 : app.viewPly;
  if (i < 0) await board.show(st.start_fen, null);
  else await board.show(st.plies[i].fen_after, st.plies[i].uci, {arrow: true});
}

export async function renderLab(app, board, {gotoPly}) {
  latest = {app, board, gotoPly};
  paint(app);
  if (!board) return;
  if (busy) { again = true; return; }
  busy = true;
  let release; idle = new Promise((r) => { release = r; });
  try { do { again = false; await syncBoard(); } while (again); } finally { busy = false; release(); }
}

document.addEventListener("click", (e) => {
  if (!latest || !e.target.closest("#lab")) return;
  const t = e.target.closest("[data-ply]");
  if (t) latest.gotoPly(+t.dataset.ply);
});
