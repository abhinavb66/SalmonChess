import * as api from "./api.js";
import {createBoard} from "./board.js";
import {renderPlay, whenIdle as playIdle} from "./play.js";
import {renderLobby} from "./lobby.js";
import {renderLab, paintThinking, whenIdle as labIdle} from "./lab.js";
import {loadSettings, loadLastSetup, saveLastSetup, initSettingsDialog} from "./settings.js";

const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const TABS = ["lobby", "play", "lab"];

export const app = {state: null, engines: [], settings: loadSettings(), viewPly: null, thinking: null, moving: false, flipped: false, error: null, thought: null};

//per-tab render hooks
export const renderers = {lobby: () => renderLobby(app, {startGame}), play: renderPlayTab, lab: renderLabTab};

let board = null, boardKey = null, creating = false, runningGen = null;
let labBoard = null, labKey = null, labCreating = false;

//set when the server may know something newer about the bot's thinking
let thoughtStale = true, asking = false;
const THOUGHT_POLL_MS = 250;

//only the Lab shows it: ask while a bot is to move, then once more for its last word
async function pollThought() {
  if (asking || current !== "lab" || !app.state || !app.state.has_game || !(app.thinking || thoughtStale)) return;
  asking = true;
  const g = gen;
  thoughtStale = false;
  try {
    const t = await api.getThinking();
    if (g === gen) { app.thought = t; paintThinking(app); }
  } catch { thoughtStale = true; } //the next tick asks again
  finally { asking = false; }
}

//bumped whenever state is replaced by something other than a response to the current game (new game, undo, resign); in-flight responses from an older gen are dropped
let gen = 0;
export const bumpGen = () => { app.thinking = null; app.moving = false; app.error = null; app.thought = null; thoughtStale = true; return ++gen; };

const rerender = () => { markError(); if (current) renderers[current](); };
const fail = (e, retry = false) => { app.error = {msg: e.message || String(e), retry}; rerender(); };
//engine errors only show on the Play card, so mark the Play tab button when one is pending
const markError = () => document.querySelector('nav a[data-tab="play"]').classList.toggle("err", !!app.error);

//shown in the board's place, so the side panel stays usable; browsers cache a failed import, hence the reload
function boardFailed(el, e) {
  el.innerHTML = `<div class="card"><p class="err" role="alert"></p></div>`;
  el.querySelector("p").textContent = `Couldn't load the board: ${e.message || e}. Reload the page to try again.`;
}

//create/recreate the board when the piece set or theme changed, then hand over to play.js
async function renderPlayTab() {
  if (!app.state || !app.state.has_game) return;
  if (creating) return; //the loop below re-checks settings and state when it finishes
  creating = true;
  try {
    while (!board || boardKey !== app.settings.pieces + "/" + app.settings.theme) {
      const key = app.settings.pieces + "/" + app.settings.theme;
      if (board) { await playIdle(); board.destroy(); board = null; }
      const el = document.getElementById("board-play");
      el.innerHTML = "";
      board = await createBoard(el, app.settings);
      boardKey = key;
    }
  } catch (e) { board = null; boardFailed(document.getElementById("board-play"), e); }
  finally { creating = false; }
  renderPlay(app, board, actions).catch((e) => fail(e));
}

//same as renderPlayTab, for the input-less Lab board
async function renderLabTab() {
  if (!app.state || !app.state.has_game) return;
  if (labCreating) return;
  labCreating = true;
  try {
    while (!labBoard || labKey !== app.settings.pieces + "/" + app.settings.theme) {
      const key = app.settings.pieces + "/" + app.settings.theme;
      if (labBoard) { await labIdle(); labBoard.destroy(); labBoard = null; }
      const el = document.getElementById("board-lab");
      el.innerHTML = "";
      labBoard = await createBoard(el, app.settings);
      labKey = key;
    }
  } catch (e) { labBoard = null; boardFailed(document.getElementById("board-lab"), e); }
  finally { labCreating = false; }
  renderLab(app, labBoard, {gotoPly: actions.gotoPly}).catch((e) => fail(e));
}

async function onHumanMove(uci) {
  const g = gen;
  app.moving = true;
  setTimeout(() => board && board.disableInput(), 0); //after cm-chessboard finishes its own move handling
  try {
    const st = await api.move(uci);
    if (g !== gen) return;
    app.moving = false; app.error = null;
    setState(st); runEngines();
  } catch (e) { if (g === gen) { app.moving = false; fail(e); } }
}

async function call(fn) {
  const g = bumpGen(); app.viewPly = null;
  try {
    const st = await fn();
    if (g !== gen) return; //a newer action (e.g. rematch) superseded this one
    setState(st);
  } catch (e) { if (g !== gen) return; fail(e); }
  runEngines();
}

const actions = {
  humanMove: onHumanMove,
  undo: () => call(api.undo),
  resign: () => call(api.resign),
  flip() { app.flipped = !app.flipped; rerender(); },
  newGame() { location.hash = "lobby"; },
  rematch() {
    const st = app.state, other = (c) => (c === "w" ? "b" : "w");
    const eng = st.human_color === "w" ? st.engine_black_id : st.engine_white_id;
    const fen = st.start_fen === START_FEN ? {} : {fen: st.start_fen};
    const setup = st.mode === "human_vs_engine" ? {mode: st.mode, human_color: other(st.human_color), engine_white_id: eng, engine_black_id: eng, ...fen}
      : st.mode === "engine_vs_engine" ? {mode: st.mode, engine_white_id: st.engine_black_id, engine_black_id: st.engine_white_id, ...fen}
      : {mode: st.mode, ...fen};
    startGame(setup).catch((e) => fail(e));
  },
  gotoPly(n) { //the last ply is the live position
    app.viewPly = n === null || n >= app.state.plies.length - 1 ? null : Math.max(-1, n);
    rerender();
  },
  retry() { app.error = null; rerender(); runEngines(); },
};

let current = null;

export function showTab(name) {
  if (!TABS.includes(name)) name = "lobby";
  if ((name === "play" || name === "lab") && !(app.state && app.state.has_game)) name = "lobby";
  if (location.hash !== "#" + name) { location.hash = name; return; }
  current = name;
  thoughtStale = true;
  markTab(name);
  renderers[name]();
}

function markTab(name) {
  TABS.forEach((t) => {
    document.getElementById(t).classList.toggle("on", t === name);
    const a = document.querySelector(`nav a[data-tab="${t}"]`);
    a.classList.toggle("on", t === name);
    if (t === name) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  });
}

export function setState(payload) {
  app.state = payload;
  thoughtStale = true;
  if (current) renderers[current]();
}

function applyAppearance() {
  document.body.dataset.pieces = app.settings.pieces;
  document.body.dataset.theme = app.settings.theme;
}

//single-flight loop: play engine moves until it is a human's turn or the game ends
async function runEngines() {
  const g = gen;
  if (runningGen === g) return;
  runningGen = g;
  try {
    while (g === gen && app.state.has_game && !app.state.is_game_over && !app.state.is_human_turn) {
      app.thinking = app.state.turn; rerender();
      try {
        const st = await api.engineMove();
        if (g !== gen) break;
        app.thinking = null; app.error = null;
        setState(st);
      } catch (e) { if (g === gen) { app.thinking = null; fail(e, true); } break; }
      if (app.state.mode === "engine_vs_engine") await new Promise((r) => setTimeout(r, 350));
    }
  } finally { if (runningGen === g) runningGen = null; }
}

export async function startGame(setup) {
  bumpGen(); //before the await: drop the old game's in-flight engine reply
  let payload;
  try { payload = await api.newGame({...setup, movetime_ms: app.settings.movetimeMs}); }
  catch (e) {
    //re-sync with whatever the server kept; not awaited, or a hung server would keep the lobby disabled
    const g = gen;
    api.getState().then((st) => { if (g === gen) setState(st); }, () => {}).then(() => { if (g === gen) runEngines(); });
    throw e;
  }
  bumpGen();
  saveLastSetup(setup);
  app.viewPly = null; app.flipped = false;
  setState(payload);
  showTab("play");
  runEngines();
}

async function init() {
  initSettingsDialog({
    onChange(s) { app.settings = s; applyAppearance(); rerender(); },
    onLoadFen(fen) {
      const last = loadLastSetup() || {mode: "human_vs_engine", human_color: "w", engine_white_id: "salmon_nnue", engine_black_id: "salmon_nnue"};
      return startGame({...last, fen}); //settings.js shows a rejection inline
    },
  });
  applyAppearance();
  window.addEventListener("hashchange", () => showTab(location.hash.slice(1)));
  setInterval(pollThought, THOUGHT_POLL_MS);
  boot();
}

async function boot() {
  try {
    [app.state, app.engines] = await Promise.all([api.getState(), api.getEngines()]);
  } catch (e) {
    showLoadError(e);
    return;
  }
  const h = location.hash.slice(1);
  showTab(h || (app.state.has_game ? "play" : "lobby"));
  runEngines(); //resume after a reload with a bot to move
}

//server down/500: show the lobby section with a message and a Retry button
function showLoadError(e) {
  markTab("lobby");
  const el = document.getElementById("lobby");
  el.innerHTML = `<div class="card load-error"><p>Couldn't reach the SalmonChess server. Is <code>python UI/server.py</code> running?</p><p class="note"></p><button class="btn primary">Retry</button></div>`;
  el.querySelector(".note").textContent = e.message;
  el.querySelector("button").addEventListener("click", () => { el.innerHTML = ""; boot(); });
}

init();
