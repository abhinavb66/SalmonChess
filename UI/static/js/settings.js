const DEFAULTS = {movetimeMs: 1000, pieces: "standard", theme: "default"};

function read(key) {
  try { return JSON.parse(localStorage.getItem(key)); } catch { return null; }
}

export const loadSettings = () => ({...DEFAULTS, ...read("salmon.settings")});
export const saveSettings = (s) => localStorage.setItem("salmon.settings", JSON.stringify(s));
export const loadLastSetup = () => read("salmon.lastSetup");
export const saveLastSetup = (setup) => {
  const {fen, ...rest} = setup;
  localStorage.setItem("salmon.lastSetup", JSON.stringify(rest));
};

export function initSettingsDialog({onChange, onLoadFen}) {
  const dlg = document.getElementById("settings");
  const mt = document.getElementById("set-movetime");
  const pieces = document.getElementById("set-pieces");
  const theme = document.getElementById("set-theme");
  const fen = document.getElementById("set-fen");
  const fill = () => {
    const s = loadSettings();
    mt.value = s.movetimeMs; pieces.value = s.pieces; theme.value = s.theme;
  };
  const change = () => {
    const s = {
      movetimeMs: Math.min(5000, Math.max(100, parseInt(mt.value, 10) || DEFAULTS.movetimeMs)),
      pieces: pieces.value,
      theme: theme.value,
    };
    mt.value = s.movetimeMs;
    saveSettings(s);
    onChange(s);
  };
  [mt, pieces, theme].forEach((el) => el.addEventListener("change", change));
  document.getElementById("gear").addEventListener("click", () => { fill(); document.getElementById("set-err").textContent = ""; dlg.showModal(); });
  const err = document.getElementById("set-err");
  let loading = false;
  const load = async () => {
    const v = fen.value.trim();
    if (!v || loading) return;
    loading = true; err.textContent = "";
    try { await onLoadFen(v); dlg.close(); } catch (e) { err.textContent = e.message || String(e); }
    finally { loading = false; }
  };
  document.getElementById("set-load-fen").addEventListener("click", load);
  fen.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); load(); } });
}
