//Lab tab: tiles, eval graph, biggest swings; renders the payload and syncs its own board
import {esc, moveLabel, orientation} from "./play.js";

const $ = (id) => document.getElementById(id);
const pawns = (cp) => (cp > 0 ? "+" : "") + (cp / 100).toFixed(1);
const W = 600, H = 170, MID = H / 2, CLAMP = 1000;

let latest = null, busy = false, again = false, idle = Promise.resolve();
export const whenIdle = () => idle;

function graph(st, cur) {
  const cps = [st.start_eval_cp, ...st.plies.map((p) => p.eval_cp_after)];
  const x = (k) => (cps.length === 1 ? W / 2 : 8 + (k / (cps.length - 1)) * (W - 16));
  const y = (cp) => MID - (Math.max(-CLAMP, Math.min(CLAMP, cp)) / CLAMP) * (MID - 6);
  const pts = cps.map((cp, k) => [x(k), y(cp)]);
  const line = cps.length === 1 ? `8,${pts[0][1]} ${W - 8},${pts[0][1]}` : pts.map((p) => p.join(",")).join(" ");
  const top = st.swings[0];
  const dots = pts.map((p, k) => `<circle class="pt" data-ply="${k - 1}" cx="${p[0]}" cy="${p[1]}" r="9" fill="transparent"/>`).join("");
  const mark = top ? `<circle cx="${pts[top.ply + 1][0]}" cy="${pts[top.ply + 1][1]}" r="5" fill="#e5685f"/>` : "";
  const here = `<circle cx="${pts[cur + 1][0]}" cy="${pts[cur + 1][1]}" r="4" fill="#fff"/>`;
  return `<svg viewBox="0 0 ${W} ${H}"><rect x="0" y="0" width="${W}" height="${MID}" fill="#ffffff08"/><line x1="0" y1="${MID}" x2="${W}" y2="${MID}" stroke="#2e343d"/>
    <polyline points="${line}" fill="none" stroke="#f2846b" stroke-width="2.5"/>${mark}${here}${dots}</svg>`;
}

function paint(app) {
  const st = app.state, cur = app.viewPly === null ? st.plies.length - 1 : app.viewPly;
  const cp = cur < 0 ? st.start_eval_cp : st.plies[cur].eval_cp_after;
  const bot = st.plies.filter((p) => p.think_ms != null).pop();
  const mat = st.material;
  const rows = st.swings.filter((s) => s.after_cp !== s.before_cp).map((s) =>
    `<tr data-ply="${s.ply}"><td>${esc(moveLabel(st, s.ply))} ${esc(s.san)}</td><td>${pawns(s.before_cp)} → ${pawns(s.after_cp)}</td></tr>`).join("");
  $("lab-side").innerHTML = `<div class="tiles">
      <div class="card tile"><div class="k">Evaluation</div><div class="v" style="color:var(--${cp > 0 ? "good" : cp < 0 ? "bad" : "text"})">${pawns(cp)}</div></div>
      <div class="card tile"><div class="k">Bot's last move took</div><div class="v">${bot ? (bot.think_ms / 1000).toFixed(1) + "s" : "—"}</div></div>
      <div class="card tile"><div class="k">Material</div><div class="v">${mat === 0 ? "Even" : (mat > 0 ? "White +" : "Black +") + Math.abs(mat)}</div></div>
    </div>
    <div class="card graph"><div class="note" style="margin-bottom:6px">Evaluation over the game (White's view)</div>${graph(st, cur)}</div>
    <div class="card"><div class="note" style="margin-bottom:8px">Biggest swings</div>${rows ? `<table class="swings">${rows}</table>` : `<div class="note">No swings yet.</div>`}</div>
    <div class="note">Evals come from Salmon's hand-written evaluation. Live engine thinking is on the roadmap.</div>`;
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
