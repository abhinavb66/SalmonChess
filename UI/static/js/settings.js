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
      movetimeMs: Math.max(100, parseInt(mt.value, 10) || DEFAULTS.movetimeMs),
      pieces: pieces.value,
      theme: theme.value,
    };
    saveSettings(s);
    onChange(s);
  };
  [mt, pieces, theme].forEach((el) => el.addEventListener("change", change));
  document.getElementById("gear").addEventListener("click", () => { fill(); dlg.showModal(); });
  document.getElementById("set-load-fen").addEventListener("click", () => {
    const v = fen.value.trim();
    if (!v) return;
    dlg.close();
    onLoadFen(v);
  });
}
