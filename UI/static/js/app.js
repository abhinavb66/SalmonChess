import * as api from "./api.js";
import {loadSettings, loadLastSetup, saveLastSetup, initSettingsDialog} from "./settings.js";

const TABS = ["lobby", "play", "lab"];

export const app = {state: null, engines: [], settings: loadSettings(), viewPly: null};

//per-tab render hooks; Tasks 6-8 fill these in
export const renderers = {lobby() {}, play() {}, lab() {}};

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

function runEngines() {} //Task 5 replaces this with the engine loop

export async function startGame(setup) {
  saveLastSetup(setup);
  setState(await api.newGame({...setup, movetime_ms: app.settings.movetimeMs}));
  app.viewPly = null;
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
