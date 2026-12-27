//Play tab: renders the payload (cards, eval bar, move list, status) and syncs the board; all state lives in app.js
const NAMES = {p: "pawn", n: "knight", b: "bishop", r: "rook", q: "queen"};
const GLYPH = {p: "♟", n: "♞", b: "♝", r: "♜", q: "♛"};
const ORDER = "qrbnp";
const VALUE = {p: 1, n: 3, b: 3, r: 5, q: 9};

export const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const $ = (id) => document.getElementById(id);
const btn = (act, icon, label, cls = "", dis = false) => `<button class="btn ${cls}" data-act="${act}" aria-label="${label || act}"${dis ? " disabled" : ""}><i class="ti ti-${icon}"></i>${label}</button>`;

let latest = null, busy = false, again = false, idle = Promise.resolve();
//resolves when no board sync is in flight (app.js swaps boards only then)
export const whenIdle = () => idle;

//one colour per position in engines.json; unlisted engines stay neutral
export const avatarClass = (engines, id) => {
  const i = engines.findIndex((e) => e.id === id);
  return i < 0 ? "you" : "bot" + (i % 4);
};

const engineOf = (app, color) => {
  const id = color === "w" ? app.state.engine_white_id : app.state.engine_black_id;
  return app.engines.find((e) => e.id === id) || {id, label: id, icon: "robot", elo: null};
};
const isHuman = (st, color) => st.mode === "human_vs_human" || (st.mode === "human_vs_engine" && st.human_color === color);
const sideName = (app, color) => {
  const st = app.state;
  if (st.mode === "human_vs_human") return color === "w" ? "White" : "Black";
  return isHuman(st, color) ? "You" : engineOf(app, color).label;
};

//index of the ply on show: -1 = start position, plies.length-1 = live
const shown = (app) => app.viewPly === null ? app.state.plies.length - 1 : app.viewPly;

function viewData(app) {
  const st = app.state, i = shown(app);
  if (app.viewPly === null) return {fen: st.fen, last: st.last_move, cp: st.eval_cp};
  if (i < 0) return {fen: st.start_fen, last: null, cp: st.start_eval_cp};
  const p = st.plies[i];
  return {fen: p.fen_after, last: p.uci, cp: p.eval_cp_after};
}

export function orientation(app) {
  const st = app.state;
  const base = st.mode === "human_vs_engine" ? st.human_color : "w";
  return app.flipped ? (base === "w" ? "b" : "w") : base;
}

function evalBar(app, orient) {
  const cp = Math.max(-1000, Math.min(1000, viewData(app).cp));
  const white = 50 + cp / 20;
  const el = $("pl-eval");
  el.style.flexDirection = orient === "w" ? "column" : "column-reverse";
  el.title = "Evaluation, White's view";
  el.innerHTML = `<div class="black" style="flex:0 0 ${100 - white}%"></div><span class="${white < 12 ? "dark" : ""}">${(cp > 0 ? "+" : "") + (cp / 100).toFixed(1)}</span>`;
}

function card(app, color) {
  const st = app.state, i = shown(app);
  const human = isHuman(st, color);
  const eng = human ? null : engineOf(app, color);
  const upto = st.plies.slice(0, i + 1);
  const taken = upto.filter((p) => p.color === color && p.captured).map((p) => p.captured).sort((a, b) => ORDER.indexOf(a) - ORDER.indexOf(b));
  //live: server material (counts promotions); reviewing: derived from captures up to that ply
  const lead = app.viewPly === null ? st.material : upto.reduce((s, p) => s + (p.captured ? (p.color === "w" ? 1 : -1) * VALUE[p.captured] : 0), 0);
  const ahead = Math.max(0, color === "w" ? lead : -lead);
  const sub = human ? (st.mode === "human_vs_human" ? "" : color === "w" ? "White" : "Black") : (eng.elo ? "~" + eng.elo : "");
  const think = app.thinking === color ? `<span class="thinking">thinking <span class="dots"><b></b><b></b><b></b></span></span>` : "";
  return `<div class="player"><div class="av ${human ? "you" : avatarClass(app.engines, eng.id)}"><i class="ti ti-${human ? "user" : esc(eng.icon || "robot")}"></i></div>
    <div><div>${esc(sideName(app, color))}</div><div class="sub">${esc(sub)}</div></div>
    <div class="captured">${taken.map((c) => GLYPH[c]).join("")}${ahead ? ` <span class="adv">+${ahead}</span>` : ""}</div>${think}</div>`;
}

function statusHtml(app) {
  const st = app.state;
  if (app.error) return `<span class="err">${esc(app.error.msg)}</span>${app.error.retry ? `<div class="actrow">${btn("retry", "refresh", "Retry")}</div>` : ""}`;
  if (app.viewPly !== null) {
    const i = app.viewPly;
    return `<strong>${i < 0 ? "Start position" : "Move " + esc(st.plies[i].san)}.</strong> Reviewing an earlier position.<div class="actrow">${btn("live", "player-play", "Back to live", "primary")}</div>`;
  }
  if (st.is_game_over) {
    const head = st.result_reason === "stopped" ? "Match stopped"
      : st.result === "1/2-1/2" ? `Draw by ${st.result_reason}`
      : `${st.result === "1-0" ? "White" : "Black"} wins by ${st.result_reason}`;
    return `<strong>${esc(head)}.</strong> ${esc(st.result)}<div class="actrow">${btn("rematch", "repeat", "Rematch", "primary")}${btn("lobby", "home", "Back to lobby")}</div>`;
  }
  const last = st.plies[st.plies.length - 1];
  let said = "";
  if (last) {
    const sq = last.uci.slice(2, 4), name = sideName(app, last.color);
    if (!last.captured) said = `${name} played ${last.san}.`;
    else if (st.mode === "human_vs_engine" && name !== "You") said = `${name} took your ${NAMES[last.captured]} on ${sq}.`;
    else said = `${name} took a ${NAMES[last.captured]} on ${sq}.`;
  }
  const turn = isHuman(st, st.turn)
    ? (st.mode === "human_vs_human" ? (st.turn === "w" ? "White" : "Black") + " to move." : "Your move.")
    : `${sideName(app, st.turn)} is thinking…`;
  return `<strong>${esc(turn)}</strong>${st.is_check ? " Check." : ""} ${esc(said)}`;
}

//"3." / "2..." for ply index i (same numbering as the move list)
export function moveLabel(st, i) {
  const k = i + (st.start_turn === "b" ? 1 : 0), n = st.start_fullmove + Math.floor(k / 2);
  return k % 2 ? n + "..." : n + ".";
}

function moveTable(app) {
  const st = app.state, cur = shown(app);
  const cell = (i) => i === null ? `<td class="m"></td>` : `<td class="m${i === cur ? " cur" : ""}" data-ply="${i}">${esc(st.plies[i].san)}</td>`;
  const idx = st.plies.map((_, i) => i);
  if (st.start_turn === "b") idx.unshift(null);
  let rows = "";
  for (let k = 0; k < idx.length; k += 2) {
    const n = st.start_fullmove + k / 2, w = idx[k], b = idx[k + 1] ?? null;
    if (w === null) rows += `<tr><td class="n">${n}...</td>${cell(b).replace("<td", '<td colspan="2"')}</tr>`;
    else rows += `<tr><td class="n">${n}.</td>${cell(w)}${cell(b)}</tr>`;
  }
  return rows ? `<table class="moves">${rows}</table>` : `<div class="note">No moves yet.</div>`;
}

function side(app) {
  const st = app.state, evs = st.mode === "engine_vs_engine";
  const noBack = !st.plies.length || shown(app) < 0, live = app.viewPly === null;
  $("pl-side").innerHTML = `<div class="card status">${statusHtml(app)}</div>
    <div class="card movebox">${moveTable(app)}</div>
    <div class="navrow">${btn("first", "chevrons-left", "", "", noBack)}${btn("prev", "chevron-left", "", "", noBack)}${btn("next", "chevron-right", "", "", live)}${btn("last", "chevrons-right", "", "", live)}</div>
    <div class="actrow">${evs ? "" : btn("undo", "arrow-back-up", "Undo", "", !st.plies.length)}${btn("flip", "arrows-up-down", "Flip")}${st.is_game_over ? "" : btn("resign", "flag", evs ? "Stop match" : "Resign")}</div>
    ${btn("lobby", "plus", "New game", "primary")}`;
  const box = $("pl-side").querySelector(".movebox"), c = box.querySelector(".cur");
  if (c) box.scrollTop = c.offsetTop - box.clientHeight / 2;
}

function paint(app) {
  const orient = orientation(app);
  evalBar(app, orient);
  $("pl-top").innerHTML = card(app, orient === "w" ? "b" : "w");
  $("pl-bot").innerHTML = card(app, orient);
  side(app);
}

async function syncBoard() {
  const {app, board, actions} = latest;
  const orient = orientation(app);
  if (board.orientation() !== orient) await board.setOrientation(orient);
  board.disableInput(); //off while animating and while a human move is in flight
  const st = app.state, v = viewData(app);
  await board.show(v.fen, v.last);
  if (app.state === st && app.viewPly === null && !st.is_game_over && st.is_human_turn && !app.moving) {
    board.enableInput(st.legal_moves, st.turn, actions.humanMove);
  }
}

//actions: {humanMove, undo, flip, resign, newGame, rematch, gotoPly, retry}
//board is null when it couldn't be created: cards, moves and controls still work
export async function renderPlay(app, board, actions) {
  latest = {app, board, actions};
  paint(app);
  if (!board) return;
  if (busy) { again = true; return; }
  busy = true;
  let release; idle = new Promise((r) => { release = r; });
  try { do { again = false; await syncBoard(); } while (again); } finally { busy = false; release(); }
}

function step(app, actions, to) {
  if (to === "first") return actions.gotoPly(-1);
  if (to === "last") return actions.gotoPly(null);
  const i = shown(app) + (to === "next" ? 1 : -1);
  actions.gotoPly(i >= app.state.plies.length - 1 ? null : Math.max(-1, i));
}

document.addEventListener("click", (e) => {
  if (!latest || !e.target.closest("#play")) return;
  const {app, actions} = latest;
  const m = e.target.closest("td[data-ply]");
  if (m) return actions.gotoPly(+m.dataset.ply);
  const b = e.target.closest("[data-act]");
  if (!b || b.disabled) return;
  const a = b.dataset.act;
  if (["first", "prev", "next", "last"].includes(a)) step(app, actions, a);
  else if (a === "live") actions.gotoPly(null);
  else actions[a === "lobby" ? "newGame" : a]();
});

document.addEventListener("keydown", (e) => {
  if (!latest || !$("play").classList.contains("on") || e.target.closest("input,select,textarea,dialog") || e.altKey || e.ctrlKey || e.metaKey) return;
  const to = {ArrowLeft: "prev", ArrowRight: "next", Home: "first", End: "last"}[e.key];
  if (to && latest.app.state.plies.length) { e.preventDefault(); step(latest.app, latest.actions, to); }
});
