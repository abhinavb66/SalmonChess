const DEFAULTS = {movetimeMs: 1000, pieces: "standard", theme: "default"};

function read(key) {
  try { return JSON.parse(localStorage.getItem(key)); } catch { return null; }
}

const clampMovetime = (v) => Math.min(5000, Math.max(100, parseInt(v, 10) || DEFAULTS.movetimeMs));

//stored values get the dialog's limits too: they may be stale or hand-edited
export const loadSettings = () => {
  const s = {...DEFAULTS, ...read("salmon.settings")};
  return {...s, movetimeMs: clampMovetime(s.movetimeMs)};
};
export const saveSettings = (s) => localStorage.setItem("salmon.settings", JSON.stringify(s));
//setups saved before SalmonPure became SalmonNNUEPure have its old id
export const loadLastSetup = () => {
  const s = read("salmon.lastSetup");
  for (const k of ["engine_white_id", "engine_black_id"]) {
    if (s && s[k] === "salmon_pure") s[k] = "salmon_nnue_pure";
  }
  return s;
};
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
      movetimeMs: clampMovetime(mt.value),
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
