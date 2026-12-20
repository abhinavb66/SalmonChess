async function call(method, url, body) {
  const r = await fetch(url, {
    method,
    headers: body ? {"Content-Type": "application/json"} : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
  return data;
}

export const getState = () => call("GET", "/api/state");
export const getEngines = () => call("GET", "/api/engines");
export const newGame = (setup) => call("POST", "/api/new_game", setup);
export const move = (uci) => call("POST", "/api/move", {uci});
export const engineMove = () => call("POST", "/api/engine_move", {});
export const undo = () => call("POST", "/api/undo", {});
export const resign = () => call("POST", "/api/resign", {});
