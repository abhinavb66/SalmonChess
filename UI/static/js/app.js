import * as api from "./api.js";
import {createBoard} from "./board.js";
import {loadSettings, loadLastSetup, saveLastSetup, initSettingsDialog} from "./settings.js";

const TABS = ["lobby", "play", "lab"];

export const app = {state: null, engines: [], settings: loadSettings(), viewPly: null};

//per-tab render hooks; Tasks 6-8 fill these in
export const renderers = {lobby() {}, play: renderPlay, lab() {}};

let board = null, boardKey = null, boardBusy = false, running = false;

function setStatus(msg) { document.getElementById("play-status").textContent = msg || ""; }

//draw the live position and enable input only on a human's turn (Task 6 adds ply review)
async function renderPlay() {
  const st = app.state;
  if (!st || !st.has_game || boardBusy) return;
  boardBusy = true;
  try {
    const key = app.settings.pieces + "/" + app.settings.theme;
    if (board && boardKey !== key) { board.destroy(); board = null; }
    if (!board) { board = await createBoard(document.getElementById("board-play"), app.settings); boardKey = key; }
    const orient = st.mode === "human_vs_engine" ? st.human_color : "w";
    if (board.orientation() !== orient) board.setOrientation(orient);
    await board.show(st.fen, st.last_move);
    board.disableInput();
    if (!st.is_game_over && st.is_human_turn) board.enableInput(st.legal_moves, st.turn, onHumanMove);
  } finally { boardBusy = false; }
  if (app.state !== st) renderPlay(); //state moved on while we were awaiting
}

async function onHumanMove(uci) {
  try { setState(await api.move(uci)); setStatus(""); runEngines(); }
  catch (e) { setStatus(e.message); renderPlay(); }
}

let current = null;

export function showTab(name) {
  if (!TABS.includes(name)) name = "lobby";
  if ((name === "play" || name === "lab") && !(app.state && app.state.has_game)) name = "lobby";
  if (location.hash !== "#" + name) { location.hash = name; return; }
  current = name;
  TABS.forEach((t) => {
    document.getElementById(t).classList.toggle("on", t === name);
    document.querySelector(`nav a[data-tab="${t}"]`).classList.toggle("on", t === name);
  });
  renderers[name]();
}

export function setState(payload) {
  app.state = payload;
  if (current) renderers[current]();
}

function applyAppearance() {
  document.body.dataset.pieces = app.settings.pieces;
  document.body.dataset.theme = app.settings.theme;
}

//single-flight loop: play engine moves until it is a human's turn or the game ends
async function runEngines() {
  if (running) return;
  running = true;
  try {
    while (app.state.has_game && !app.state.is_game_over && !app.state.is_human_turn) {
      app.thinking = app.state.turn;
      try { setState(await api.engineMove()); setStatus(""); }
      catch (e) { setStatus(e.message); break; }
      finally { app.thinking = null; }
      if (app.state.mode === "engine_vs_engine") await new Promise((r) => setTimeout(r, 350));
    }
  } finally { running = false; }
}

export async function startGame(setup) {
  const payload = await api.newGame({...setup, movetime_ms: app.settings.movetimeMs});
  saveLastSetup(setup);
  app.viewPly = null;
  setState(payload);
  showTab("play");
  runEngines();
}

async function init() {
  initSettingsDialog({
    onChange(s) { app.settings = s; applyAppearance(); if (current) renderers[current](); },
    onLoadFen(fen) {
      const last = loadLastSetup() || {mode: "human_vs_human"};
      startGame({...last, fen}).catch((e) => alert(e.message));
    },
  });
  applyAppearance();
  window.addEventListener("hashchange", () => showTab(location.hash.slice(1)));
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
}

//server down/500: show the lobby section with a message and a Retry button
function showLoadError(e) {
  TABS.forEach((t) => document.getElementById(t).classList.toggle("on", t === "lobby"));
  const el = document.getElementById("lobby");
  el.innerHTML = `<div class="card load-error"><p>Couldn't reach the SalmonChess server. Is <code>python UI/server.py</code> running?</p><p class="note"></p><button class="btn primary">Retry</button></div>`;
  el.querySelector(".note").textContent = e.message;
  el.querySelector("button").addEventListener("click", () => { el.innerHTML = ""; boot(); });
}

init();
