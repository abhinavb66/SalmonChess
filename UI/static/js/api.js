//above the server's worst case (10s per handshake step, two engines), so its own error arrives first
const START_TIMEOUT_MS = 45000;

async function call(method, url, body, signal) {
  const r = await fetch(url, {
    method,
    headers: body ? {"Content-Type": "application/json"} : {},
    body: body ? JSON.stringify(body) : undefined,
    signal,
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
  return data;
}

export const getState = () => call("GET", "/api/state");
export const getThinking = () => call("GET", "/api/thinking");
export const getEngines = () => call("GET", "/api/engines");
export async function newGame(setup) {
  const abort = new AbortController(), timer = setTimeout(() => abort.abort(), START_TIMEOUT_MS);
  try { return await call("POST", "/api/new_game", setup, abort.signal); }
  catch (e) { throw abort.signal.aborted ? new Error("Starting the game timed out. Check that the server is responding, then try again.") : e; }
  finally { clearTimeout(timer); }
}
export const move = (uci) => call("POST", "/api/move", {uci});
export const engineMove = () => call("POST", "/api/engine_move", {});
export const undo = () => call("POST", "/api/undo", {});
export const resign = () => call("POST", "/api/resign", {});
