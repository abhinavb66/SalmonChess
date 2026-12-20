const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));

const choice = {}; //selected colour per engine id; survives re-renders
let error = "";

const card = (e) => {
  const sel = choice[e.id] || "w";
  const seg = ["w", "random", "b"].map((c) => `<button type="button" data-seg="${c}" class="${c === sel ? "on" : ""}">${{w: "White", random: "Random", b: "Black"}[c]}</button>`).join("");
  return `<div class="card bot" data-eng="${esc(e.id)}">
    <div class="top"><div class="av ${e.id === "salmon_nnue" ? "nnue" : "cls"}"><i class="ti ti-${esc(e.icon || "robot")}"></i></div>
      <div><h2>${esc(e.label)}</h2>${e.elo ? `<div class="elo">~${esc(e.elo)}</div>` : ""}</div></div>
    ${e.blurb ? `<p>${esc(e.blurb)}</p>` : ""}
    ${e.tags && e.tags.length ? `<div class="chips">${e.tags.map((t) => `<span class="chip">${esc(t)}</span>`).join("")}</div>` : ""}
    <div class="seg">${seg}</div>
    <button type="button" class="btn primary" data-play>Play ${esc(e.label)}</button>
  </div>`;
};

const special = (cls, icon, title, text, btn, attr) => `<div class="card bot watch"><div class="av ${cls}"><i class="ti ti-${icon}"></i></div>
  <h2>${title}</h2><p>${text}</p><button type="button" class="btn" ${attr}>${btn}</button></div>`;

export function renderLobby(app, {startGame}) {
  const el = document.getElementById("lobby");
  const s = app.settings;
  el.innerHTML = `<div class="hero"><h1>Pick your opponent</h1><p>Three engines, built from scratch. One calculates, one has intuition, one does both.</p></div>
    <div class="bots">${app.engines.map(card).join("")}
      ${special("", "swords", "Watch them fight", "Salmon vs SalmonNNUE.", "Start match", "data-watch")}
      ${special("", "users", "Play a friend", "Two players, one board.", "Start game", "data-friend")}
    </div>
    <div class="lobbyerr err" role="alert">${esc(error)}</div>
    <div class="lobbyfoot"><i class="ti ti-clock"></i> Bot thinks ${s.movetimeMs / 1000}s per move · <i class="ti ti-chess"></i> Piece set: ${esc(s.pieces)}
      <a href="#" class="setlink" style="margin-left:auto">Change in settings</a></div>`;
  const go = (setup) => {
    if (el.classList.contains("busy")) return; //one start at a time
    error = ""; el.querySelector(".lobbyerr").textContent = "";
    el.classList.add("busy"); el.querySelectorAll("button").forEach((b) => { b.disabled = true; });
    startGame(setup).catch((e) => { error = e.message || String(e); el.querySelector(".lobbyerr").textContent = error; })
      .finally(() => { el.classList.remove("busy"); el.querySelectorAll("button").forEach((b) => { b.disabled = false; }); });
  };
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
    else if (t.hasAttribute("data-watch")) go({mode: "engine_vs_engine", engine_white_id: "salmon", engine_black_id: "salmon_nnue"});
    else if (t.hasAttribute("data-friend")) go({mode: "human_vs_human"});
    else if (t.classList.contains("setlink")) { ev.preventDefault(); document.getElementById("gear").click(); }
  };
}
