"""Tests for the Flask UI server state payload (fake engines, no subprocesses)."""

import json
import os
import shutil
import subprocess
import sys
import time

import chess

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "UI"))
import server  # noqa: E402
import uci_client  # noqa: E402


class FakeUCIClient:
    def __init__(self, cmd=None):
        self.cmd = cmd

    def bestmove(self, board, movetime_ms=1000, on_info=None):
        return sorted(m.uci() for m in board.legal_moves)[0]

    def quit(self):
        pass


server.UCIClient = FakeUCIClient


def client():
    server.state.clear()
    server.state.update(server._new_state())
    return server.app.test_client()


def test_has_game_flag():
    c = client()
    assert c.get("/api/state").get_json()["has_game"] is False
    c.post("/api/new_game", json={"mode": "human_vs_human"})
    assert c.get("/api/state").get_json()["has_game"] is True


def test_plies_san_eval_capture():
    c = client()
    c.post("/api/new_game", json={"mode": "human_vs_human"})
    for u in ["e2e4", "d7d5", "e4d5"]:
        s = c.post("/api/move", json={"uci": u}).get_json()
    assert [p["san"] for p in s["plies"]] == ["e4", "d5", "exd5"]
    assert [p["captured"] for p in s["plies"]] == [None, None, "p"]
    assert [p["color"] for p in s["plies"]] == ["w", "b", "w"]
    assert s["plies"][-1]["fen_after"] == s["fen"]
    assert all(isinstance(p["eval_cp_after"], int) for p in s["plies"])
    assert all(p["think_ms"] is None for p in s["plies"])
    assert s["material"] == 1
    assert s["start_fen"] == chess.STARTING_FEN and s["start_fullmove"] == 1


def test_engine_ply_records_think_ms():
    c = client()
    c.post("/api/new_game", json={"mode": "human_vs_engine", "human_color": "b",
                                  "engine_white_id": "salmon"})
    s = c.post("/api/engine_move").get_json()
    assert len(s["plies"]) == 1 and isinstance(s["plies"][0]["think_ms"], int)


def test_plies_from_fen_black_to_move():
    fen = "4k3/8/8/8/8/8/4P3/4K3 b - - 0 37"
    c = client()
    c.post("/api/new_game", json={"mode": "human_vs_human", "fen": fen})
    s = c.post("/api/move", json={"uci": "e8d7"}).get_json()
    assert s["start_turn"] == "b" and s["start_fullmove"] == 37
    assert s["plies"][0]["san"] == "Kd7" and s["material"] == 1


def test_promotion_with_explicit_piece():
    fen = "8/4P3/8/8/8/8/8/k6K w - - 0 1"
    c = client()
    c.post("/api/new_game", json={"mode": "human_vs_human", "fen": fen})
    s = c.post("/api/move", json={"uci": "e7e8n"}).get_json()
    assert s["plies"][0]["san"] == "e8=N"


def test_en_passant_captured_is_pawn():
    c = client(); c.post("/api/new_game", json={"mode": "human_vs_human"})
    for u in ["e2e4", "a7a6", "e4e5", "d7d5", "e5d6"]:
        s = c.post("/api/move", json={"uci": u}).get_json()
    assert s["plies"][-1]["captured"] == "p" and s["plies"][-1]["san"] == "exd6"


def test_threefold_is_claimed():
    c = client(); c.post("/api/new_game", json={"mode": "human_vs_human"})
    for i, u in enumerate(["g1f3", "g8f6", "f3g1", "f6g8"] * 2):
        s = c.post("/api/move", json={"uci": u}).get_json()
        if i == 6:
            assert not s["is_game_over"]  #not claimed one move early
    assert s["is_game_over"] and s["result"] == "1/2-1/2"
    assert s["result_reason"] == "threefold repetition"


def test_fifty_move_rule():
    c = client()
    c.post("/api/new_game", json={"mode": "human_vs_human", "fen": "4k3/8/8/8/8/8/8/4K2R w - - 99 80"})
    s = c.post("/api/move", json={"uci": "h1h2"}).get_json()
    assert s["is_game_over"] and s["result"] == "1/2-1/2" and s["result_reason"] == "fifty-move rule"


def test_swings_top3_by_abs_change():
    c = client(); c.post("/api/new_game", json={"mode": "human_vs_human"})
    for u in ["e2e4", "d7d5", "f1c4", "d5c4"]:
        s = c.post("/api/move", json={"uci": u}).get_json()
    sw = s["swings"]
    assert len(sw) == 3 and sw[0]["san"] == "dxc4"
    deltas = [abs(x["after_cp"] - x["before_cp"]) for x in sw]
    assert deltas == sorted(deltas, reverse=True)


def test_engines_metadata():
    c = client()
    es = {e["id"]: e for e in c.get("/api/engines").get_json()}
    assert isinstance(es["salmon"]["elo"], int) and es["salmon_nnue"]["icon"] == "brain"
    assert isinstance(es["salmon"]["tags"], list)


def test_checkmate_reason():
    c = client(); c.post("/api/new_game", json={"mode": "human_vs_human"})
    for u in ["f2f3", "e7e5", "g2g4", "d8h4"]:
        s = c.post("/api/move", json={"uci": u}).get_json()
    assert s["result"] == "0-1" and s["result_reason"] == "checkmate"


def test_resign_human_vs_engine():
    c = client(); c.post("/api/new_game", json={"mode": "human_vs_engine", "human_color": "w",
                                                "engine_black_id": "salmon_nnue"})
    s = c.post("/api/resign").get_json()
    assert s["is_game_over"] and s["result"] == "0-1" and s["result_reason"] == "resignation"


def test_resign_human_vs_human_side_to_move():
    c = client(); c.post("/api/new_game", json={"mode": "human_vs_human"})
    c.post("/api/move", json={"uci": "e2e4"})
    s = c.post("/api/resign").get_json()
    assert s["result"] == "1-0"


def test_stop_engine_match():
    c = client(); c.post("/api/new_game", json={"mode": "engine_vs_engine",
                         "engine_white_id": "salmon", "engine_black_id": "salmon_nnue"})
    s = c.post("/api/resign").get_json()
    assert s["is_game_over"] and s["result"] == "*" and s["result_reason"] == "stopped"


def test_no_moves_after_game_over():
    c = client(); c.post("/api/new_game", json={"mode": "human_vs_engine", "human_color": "w",
                                                "engine_black_id": "salmon"})
    c.post("/api/resign")
    assert c.post("/api/move", json={"uci": "e2e4"}).status_code == 400
    assert c.post("/api/engine_move").status_code == 400


def test_undo_trims_plies_and_clears_resign():
    c = client(); c.post("/api/new_game", json={"mode": "human_vs_human"})
    for u in ["e2e4", "d7d5", "e4d5"]:
        c.post("/api/move", json={"uci": u})
    c.post("/api/resign")
    s = c.post("/api/undo").get_json()
    assert len(s["plies"]) == 2 and s["material"] == 0
    assert not s["is_game_over"] and s["result"] is None and s["result_reason"] is None


def test_failed_new_game_keeps_previous_state():
    c = client(); c.post("/api/new_game", json={"mode": "human_vs_human"})
    c.post("/api/move", json={"uci": "e2e4"})
    r = c.post("/api/new_game", json={"mode": "human_vs_engine", "engine_id": "nope"})
    assert r.status_code == 500
    s = c.get("/api/state").get_json()
    assert s["mode"] == "human_vs_human" and s["history"] == ["e2e4"]


def test_invalid_fen_rejected():
    c = client()
    r = c.post("/api/new_game", json={"mode": "human_vs_human", "fen": "8/8/8/8/8/8/8/K7 w - - 0 1"})
    assert r.status_code == 400 and r.get_json()["error"].startswith("invalid FEN")
    assert c.get("/api/state").get_json()["has_game"] is False


def test_illegal_move_rejected_state_unchanged():
    c = client(); c.post("/api/new_game", json={"mode": "human_vs_human"})
    r = c.post("/api/move", json={"uci": "e2e5"})
    assert r.status_code == 400
    s = c.get("/api/state").get_json()
    assert s["history"] == [] and s["turn"] == "w"


def test_undo_human_vs_engine_pops_two():
    c = client(); c.post("/api/new_game", json={"mode": "human_vs_engine", "human_color": "w"})
    c.post("/api/move", json={"uci": "e2e4"}); c.post("/api/engine_move")
    c.post("/api/move", json={"uci": "d2d4"}); c.post("/api/engine_move")
    s = c.post("/api/undo").get_json()
    assert len(s["plies"]) == 2 and s["history"][0] == "e2e4" and s["turn"] == "w"


def test_undo_after_promotion_restores_pawn():
    fen = "8/4P3/8/8/8/8/8/k6K w - - 0 1"
    c = client(); c.post("/api/new_game", json={"mode": "human_vs_human", "fen": fen})
    assert c.post("/api/move", json={"uci": "e7e8q"}).get_json()["material"] == 9
    s = c.post("/api/undo").get_json()
    assert s["fen"] == fen and s["material"] == 1 and s["plies"] == []


def test_non_numeric_movetime_rejected():
    c = client(); c.post("/api/new_game", json={"mode": "human_vs_human"})
    c.post("/api/move", json={"uci": "e2e4"})
    for bad in ["fast", "500", None, True, [500], float("nan"), float("inf")]:
        r = c.post("/api/new_game", json={"mode": "human_vs_human", "movetime_ms": bad})
        assert r.status_code == 400, bad
        assert "movetime_ms" in r.get_json()["error"], bad
    assert c.get("/api/state").get_json()["history"] == ["e2e4"]


def test_movetime_clamped_to_settings_limits():
    c = client()
    for sent, used in [(-5, 100), (0, 100), (100, 100), (750.9, 750), (5000, 5000),
                       (10 ** 30, 5000), (1e300, 5000)]:
        r = c.post("/api/new_game", json={"mode": "human_vs_human", "movetime_ms": sent})
        assert r.status_code == 200 and server.state["movetime_ms"] == used, sent
    c.post("/api/new_game", json={"mode": "human_vs_human"})
    assert server.state["movetime_ms"] == 1000


def test_stored_movetime_is_limited():
    node = shutil.which("node")
    if node is None:
        print("skip test_stored_movetime_is_limited (no node)")
        return
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "UI", "static", "js", "settings.js")
    #settings.js has no imports, so it loads from a data: URL with a stub localStorage
    script = """
      const {readFileSync} = await import("node:fs");
      const src = readFileSync(process.argv[1], "utf8");
      const m = await import("data:text/javascript," + encodeURIComponent(src));
      const out = [];
      for (const stored of JSON.parse(process.argv[2])) {
        globalThis.localStorage = {getItem: () => stored};
        out.push(m.loadSettings().movetimeMs);
      }
      console.log(JSON.stringify(out));
    """
    stored = [None, "not json", "{}"] + [json.dumps({"movetimeMs": v})
                                         for v in (-5, 50, 750, 99999, "abc", None, "300")]
    out = subprocess.run([node, "--input-type=module", "-e", script, path, json.dumps(stored)],
                         capture_output=True, text=True, check=True, timeout=30).stdout
    assert json.loads(out) == [1000, 1000, 1000, 100, 100, 750, 5000, 1000, 1000, 300]


def test_failed_handshake_kills_engine_process():
    made = []
    real = subprocess.Popen

    def spy(*args, **kwargs):
        made.append(real(*args, **kwargs))
        return made[-1]

    uci_client.subprocess.Popen = spy
    try:
        silent = [sys.executable, "-c", "import time; time.sleep(60)"]
        try:
            uci_client.UCIClient(cmd=silent, read_timeout=0.3)
        except TimeoutError:
            pass
        else:
            raise AssertionError("handshake should time out")
        assert made[0].poll() is not None, "engine process still running"
    finally:
        uci_client.subprocess.Popen = real
        for p in made:
            if p.poll() is None:
                p.kill()
                p.wait()


class RecordingClient(uci_client.UCIClient):
    """The real client's protocol lines, with no process behind it."""
    made = []

    def __init__(self, cmd=None):
        self.read_timeout, self.sent = 1.0, []
        RecordingClient.made.append(self)

    def _send(self, line):
        self.sent.append(line)

    def _read_until_prefix(self, prefix, timeout=None):
        board = server.state["board"]
        return "bestmove " + sorted(m.uci() for m in board.legal_moves)[0]

    def positions(self):
        return [line for line in self.sent if line.startswith("position")]

    def quit(self):
        pass


def recording_game(**setup):
    RecordingClient.made = []
    server.UCIClient = RecordingClient
    try:
        c = client()
        assert c.post("/api/new_game", json=setup).status_code == 200
    finally:
        server.UCIClient = FakeUCIClient
    return c, RecordingClient.made


def test_engine_receives_the_moves_played():
    c, (engine,) = recording_game(mode="human_vs_engine", human_color="w")
    for u in ["e2e4", "d2d4"]:
        c.post("/api/move", json={"uci": u})
        s = c.post("/api/engine_move").get_json()
    first, reply = s["history"][:2]
    assert engine.positions() == [
        f"position startpos moves {first}",
        f"position startpos moves {first} {reply} d2d4",
    ]


def test_engine_receives_moves_from_a_fen_start_and_after_undo():
    fen = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 7"
    c, (engine,) = recording_game(mode="human_vs_engine", human_color="w", fen=fen)
    #a client may send castling as king-takes-rook; engines only know e1g1
    c.post("/api/move", json={"uci": "e1h1"})
    reply = c.post("/api/engine_move").get_json()["history"][-1]
    assert engine.positions()[-1] == f"position fen {fen} moves e1g1"
    c.post("/api/undo")
    c.post("/api/move", json={"uci": "e1c1"})
    c.post("/api/engine_move")
    assert engine.positions()[-1] == f"position fen {fen} moves e1c1"
    assert reply not in engine.positions()[-1].split()


def test_engine_to_move_first_gets_the_bare_start():
    fen = "4k3/8/8/8/8/8/4P3/4K3 b - - 0 37"
    c, (engine,) = recording_game(mode="human_vs_engine", human_color="w", fen=fen)
    c.post("/api/engine_move")
    assert engine.positions() == [f"position fen {fen}"]
    c, (engine,) = recording_game(mode="human_vs_engine", human_color="b")
    c.post("/api/engine_move")
    assert engine.positions() == ["position startpos"]


def test_both_engines_in_a_match_see_the_whole_game():
    c, (white, black) = recording_game(mode="engine_vs_engine")
    for _ in range(3):
        s = c.post("/api/engine_move").get_json()
    h = s["history"]
    assert white.positions() == ["position startpos", f"position startpos moves {h[0]} {h[1]}"]
    assert black.positions() == [f"position startpos moves {h[0]}"]


def test_parse_info():
    parse = uci_client.parse_info
    assert parse("info depth 8 score cp -34 nodes 1200 nps 9000 time 133 pv e2e4 e7e5") == {
        "depth": 8, "score": {"cp": -34}, "nodes": 1200, "nps": 9000, "time_ms": 133,
        "pv": ["e2e4", "e7e5"]}
    assert parse("info score mate -2 lowerbound nodes 5")["score"] == {"mate": -2}
    assert parse("info string share e2e4 62.5 cp 12 share d2d4 20.0 mate 1 share g1f3 3.0") == {
        "shares": [("e2e4", 62.5, {"cp": 12}), ("d2d4", 20.0, {"mate": 1}), ("g1f3", 3.0, None)]}
    #anything else an engine might print is ignored, not an error
    for line in ("info string no net at x", "info string share e2e4", "info depth x",
                 "info", "info score cp", "id name Salmon"):
        assert parse(line) in (None, {}), line


FAKE_ENGINE = """
import sys, time
for line in sys.stdin:
    word = line.split()[0]
    if word == "uci": print("uciok", flush=True)
    elif word == "isready": print("readyok", flush=True)
    elif word == "go":
        print("info depth 1 score cp 5 nodes 20 pv e2e4", flush=True)
        print("info depth garbage", flush=True)
        time.sleep(0.6)
        print("info depth 2 score cp 9 nodes 90 pv d2d4 d7d5", flush=True)
        print("bestmove d2d4", flush=True)
    elif word == "quit": break
"""


def test_client_delivers_info_as_it_arrives():
    engine = uci_client.UCIClient(cmd=[sys.executable, "-u", "-c", FAKE_ENGINE])
    try:
        got = []
        move = engine.bestmove(chess.Board(), movetime_ms=100,
                               on_info=lambda i: got.append((time.monotonic(), i)))
        done = time.monotonic()
        assert move == "d2d4" and [i["depth"] for _, i in got] == [1, 2], got
        assert done - got[0][0] > 0.4, "the first report arrived only with the move"

        def broken(info):
            raise RuntimeError("boom")

        assert engine.bestmove(chess.Board(), movetime_ms=100, on_info=broken) == "d2d4"
        assert engine.bestmove(chess.Board(), movetime_ms=100) == "d2d4" and len(got) == 2
    finally:
        engine.quit()


#A fake that reports like an engine, and notes what /api/thinking says meanwhile
class ThinkingClient(FakeUCIClient):
    reports, during, late = [], [], None

    def bestmove(self, board, movetime_ms=1000, on_info=None):
        ThinkingClient.late = on_info
        ThinkingClient.during.append(server.app.test_client().get("/api/thinking").get_json())
        for report in ThinkingClient.reports:
            on_info(uci_client.parse_info(report))
            ThinkingClient.during.append(server.app.test_client().get("/api/thinking").get_json())
        return "g1f3"


def test_thinking_is_shown_live_in_san_and_kept_after_the_move():
    server.UCIClient = ThinkingClient
    try:
        ThinkingClient.during = []
        c = client()
        c.post("/api/new_game", json={"mode": "human_vs_engine", "human_color": "b",
                                      "engine_white_id": "salmon"})
        assert c.get("/api/thinking").get_json() is None
        ThinkingClient.reports = ["info depth 1 score cp 10 nodes 30 nps 1000 time 30 pv b1c3",
                                  "info depth 2 score cp -25 nodes 90 nps 2000 time 45 pv g1f3 e7e5 f3e5"]
        c.post("/api/engine_move")
        t = c.get("/api/thinking").get_json()
        ThinkingClient.late(uci_client.parse_info("info depth 3 pv a2a3"))
        assert c.get("/api/thinking").get_json() == t, "a report after the move changed the card"
    finally:
        server.UCIClient = FakeUCIClient
    start, first, second = ThinkingClient.during
    assert start["active"] and start["pv"] == [] and start["kind"] is None
    assert first["active"] and first["pv"] == ["Nc3"] and first["score"] == {"cp": 10}
    assert second["pv"] == ["Nf3", "e5", "Nxe5"] and second["kind"] == "depth"
    assert second["depth"] == 2 and second["nodes"] == 90 and second["nps"] == 2000
    #changes of mind, newest first
    assert second["candidates"] == [{"san": "Nf3", "depth": 2, "score": {"cp": -25}},
                                    {"san": "Nc3", "depth": 1, "score": {"cp": 10}}]
    assert not t["active"] and t["move"] == "Nf3" and t["pv"] == second["pv"]
    assert t["ply"] == 0 and t["color"] == "w" and t["engine_id"] == "salmon"
    assert t["move_number"] == 1 and not t["only_move"] and t["id"] == start["id"]


def test_thinking_shares_and_policy():
    for reports, kind, candidates in (
            (["info depth 3 score cp 30 nodes 800 nps 4000 time 200 pv g1f3 b8c6",
              "info string share g1f3 62.0 cp 30 share e2e4 20.0 cp -4 share a1a8 1.0"], "tree",
             [{"san": "Nf3", "share": 62.0, "score": {"cp": 30}},
              {"san": "e4", "share": 20.0, "score": {"cp": -4}}]),
            (["info nodes 1 nps 500 time 2 pv g1f3", "info string share g1f3 70.0 share e2e4 9.5"],
             "policy", [{"san": "Nf3", "share": 70.0, "score": None},
                        {"san": "e4", "share": 9.5, "score": None}])):
        server.UCIClient = ThinkingClient
        try:
            ThinkingClient.reports, ThinkingClient.during = reports, []
            c = client()
            c.post("/api/new_game", json={"mode": "human_vs_engine", "human_color": "b",
                                          "engine_white_id": "salmon"})
            c.post("/api/engine_move")
            t = c.get("/api/thinking").get_json()
        finally:
            server.UCIClient = FakeUCIClient
        #a move that is not legal here is left out rather than breaking the panel
        assert t["kind"] == kind and t["candidates"] == candidates, t


def test_thinking_is_cleared_by_undo_and_new_game():
    c = client()
    setup = {"mode": "human_vs_engine", "human_color": "w", "engine_black_id": "salmon"}
    c.post("/api/new_game", json=setup)
    for restart in (lambda: c.post("/api/undo"), lambda: c.post("/api/new_game", json=setup)):
        c.post("/api/move", json={"uci": "e2e4"})
        c.post("/api/engine_move")
        t = c.get("/api/thinking").get_json()
        #an engine that reports nothing (a book move) still says what it played
        assert t["move"] and t["kind"] is None and not t["active"], t
        restart()
        assert c.get("/api/thinking").get_json() is None


def test_thinking_stops_when_the_engine_fails():
    class Failing(FakeUCIClient):
        def bestmove(self, board, movetime_ms=1000, on_info=None):
            raise TimeoutError("gone")

    server.UCIClient = Failing
    try:
        c = client()
        c.post("/api/new_game", json={"mode": "human_vs_engine", "human_color": "b",
                                      "engine_white_id": "salmon"})
        assert c.post("/api/engine_move").status_code == 500
        assert c.get("/api/thinking").get_json() is None
    finally:
        server.UCIClient = FakeUCIClient


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"ok {name}")
    print(f"{len(tests)} passed")
