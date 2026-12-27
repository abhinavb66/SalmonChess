import {avatarClass} from "./play.js";

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));

const choice = {}; //selected colour per engine id; survives re-renders
const pair = {w: "salmon", b: "salmon_nnue"}; //engines picked for "Watch them fight"
let error = "";

const card = (e, av) => {
  const sel = choice[e.id] || "w";
  const seg = ["w", "random", "b"].map((c) => `<button type="button" data-seg="${c}" class="${c === sel ? "on" : ""}">${{w: "White", random: "Random", b: "Black"}[c]}</button>`).join("");
  return `<div class="card bot" data-eng="${esc(e.id)}">
    <div class="top"><div class="av ${av}"><i class="ti ti-${esc(e.icon || "robot")}"></i></div>
      <div><h2>${esc(e.label)}</h2>${e.elo ? `<div class="elo">~${esc(e.elo)}</div>` : ""}</div></div>
    ${e.blurb ? `<p>${esc(e.blurb)}</p>` : ""}
    ${e.tags && e.tags.length ? `<div class="chips">${e.tags.map((t) => `<span class="chip">${esc(t)}</span>`).join("")}</div>` : ""}
    <div class="seg">${seg}</div>
    <button type="button" class="btn primary" data-play>Play ${esc(e.label)}</button>
  </div>`;
};

const special = (cls, icon, title, text, btn, attr, extra = "") => `<div class="card bot watch"><div class="av ${cls}"><i class="ti ti-${icon}"></i></div>
  <h2>${title}</h2><p>${text}</p>${extra}<button type="button" class="btn" ${attr}>${btn}</button></div>`;

//a pick that engines.json doesn't list falls back to the first (White) or second (Black) engine
const picked = (engines, side) => (engines.find((e) => e.id === pair[side]) || engines[side === "w" ? 0 : 1] || engines[0] || {}).id;

const picker = (engines, side, label) => `<label>${label}<select data-watch-side="${side}">${engines.map((e) =>
  `<option value="${esc(e.id)}"${e.id === picked(engines, side) ? " selected" : ""}>${esc(e.label)}</option>`).join("")}</select></label>`;

export function renderLobby(app, {startGame}) {
  const el = document.getElementById("lobby");
  const s = app.settings;
  const set = document.querySelector(`#set-pieces option[value="${CSS.escape(s.pieces)}"]`);
  el.innerHTML = `<div class="hero"><h1>Pick your opponent</h1><p>Engines built from scratch, each thinking in its own way.</p></div>
    <div class="bots">${app.engines.map((e) => card(e, avatarClass(app.engines, e.id))).join("")}
      ${special("", "swords", "Watch them fight", "Pick two engines and watch.", "Start match", "data-watch", `<div class="pair">${picker(app.engines, "w", "White")}${picker(app.engines, "b", "Black")}</div>`)}
      ${special("", "users", "Play a friend", "Two players, one board.", "Start game", "data-friend")}
    </div>
    <div class="lobbyerr err" role="alert">${esc(error)}</div>
    <div class="lobbyfoot"><i class="ti ti-clock"></i> Bot thinks ${s.movetimeMs / 1000}s per move · <i class="ti ti-chess"></i> Piece set: ${esc(set ? set.textContent : s.pieces)}
      <a href="#" class="setlink" style="margin-left:auto">Change in settings</a></div>`;
  const go = (setup) => {
    if (el.classList.contains("busy")) return; //one start at a time
    error = ""; el.querySelector(".lobbyerr").textContent = "";
    el.classList.add("busy"); el.querySelectorAll("button, select").forEach((b) => { b.disabled = true; });
    startGame(setup).catch((e) => { error = e.message || String(e); el.querySelector(".lobbyerr").textContent = error; })
      .finally(() => { el.classList.remove("busy"); el.querySelectorAll("button, select").forEach((b) => { b.disabled = false; }); });
  };
  el.onchange = (ev) => { const side = ev.target.dataset.watchSide; if (side) pair[side] = ev.target.value; };
  el.onclick = (ev) => {
    const t = ev.target.closest("button, a");
    if (!t) return;
    const bot = t.closest("[data-eng]");
    if (t.dataset.seg) { choice[bot.dataset.eng] = t.dataset.seg; bot.querySelectorAll("[data-seg]").forEach((b) => b.classList.toggle("on", b === t)); }
    else if (t.hasAttribute("data-play")) {
      let c = choice[bot.dataset.eng] || "w";
      if (c === "random") c = Math.random() < 0.5 ? "w" : "b";
      const id = bot.dataset.eng;
      go({mode: "human_vs_engine", human_color: c, engine_white_id: id, engine_black_id: id});
    }
    else if (t.hasAttribute("data-watch")) go({mode: "engine_vs_engine", engine_white_id: picked(app.engines, "w"), engine_black_id: picked(app.engines, "b")});
    else if (t.hasAttribute("data-friend")) go({mode: "human_vs_human"});
    else if (t.classList.contains("setlink")) { ev.preventDefault(); document.getElementById("gear").click(); }
  };
}
