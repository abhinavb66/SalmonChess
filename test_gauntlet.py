import contextlib
import io
import json
import math
import os
import queue
import tempfile
import threading

import chess
import chess.engine
import chess.pgn

import gauntlet

def test_rating_even_score_one_anchor():
    elo, se = gauntlet.rating({2000: [1.0, 0.0] * 50})
    assert abs(elo - 2000) < 1e-6
    assert abs(se - 34.74) < 0.01

def test_rating_two_anchors_averages():
    elo, se = gauntlet.rating({1800: [1.0, 0.0] * 50, 2200: [1.0, 0.0] * 50})
    assert abs(elo - 2000) < 1e-6
    assert abs(se - 24.57) < 0.01

def test_rating_clamps_sweeps():
    elo, se = gauntlet.rating({2000: [1.0] * 10})
    assert math.isfinite(elo) and math.isfinite(se)
    assert abs(elo - gauntlet._perf(1.0, 2000)) < 1e-6

def test_shortfall_counts_missing_games():
    assert gauntlet.shortfall({1800: 10, 2000: 7}, [1800, 2000, 2200], 10) == 13
    assert gauntlet.shortfall({1800: 10}, [1800], 10) == 0

#Both sides of a game read off one move list
class _Scripted:
    def __init__(self, sans):
        self.sans = sans.split()

    def play(self, board, limit):
        return chess.engine.PlayResult(board.parse_san(self.sans[board.ply()]), None)

    def configure(self, options):
        pass

    def quit(self):
        pass

_FOOLS_MATE = "f3 e5 g4 Qh4#"
_QUEEN_BLUNDER = "e4 e5 Qh5 Nc6 Qxf7+ Kxf7"  #White a queen for a pawn down

#Point gauntlet's module settings at test values, and engines at the script
@contextlib.contextmanager
def _patched(sans, **settings):
    old = {k: getattr(gauntlet, k) for k in settings}
    popen = chess.engine.SimpleEngine.popen_uci
    chess.engine.SimpleEngine.popen_uci = lambda cmd: _Scripted(sans)
    try:
        for k, v in settings.items():
            setattr(gauntlet, k, v)
        with contextlib.redirect_stdout(io.StringIO()):
            yield
    finally:
        chess.engine.SimpleEngine.popen_uci = popen
        for k, v in old.items():
            setattr(gauntlet, k, v)

def _work(tasks):
    q = queue.Queue()
    for t in tasks:
        q.put(t)
    gauntlet._worker(q, threading.Lock())

#(results records, {pgn filename: parsed game}) of a worker run in directory d
def _outputs(results):
    with open(results) as f:
        records = [json.loads(l) for l in f]
    d = gauntlet.pgn_dir(results)
    games = {}
    for name in os.listdir(d):
        with open(os.path.join(d, name), encoding="utf-8") as f:
            games[name] = chess.pgn.read_game(f)
            assert chess.pgn.read_game(f) is None, name  #one game per file
        assert not games[name].errors, name
    return records, games

def test_worker_writes_a_pgn_per_game():
    with tempfile.TemporaryDirectory() as d:
        results = os.path.join(d, "salmon-pr-1800.jsonl")
        with _patched(_FOOLS_MATE, RESULTS=results, ENGINE_SCRIPT="/x/engine/SalmonPure.py",
                      SALMON_TIME="1.0", SF_TIME=0.3):
            _work([(1800, 0), (1800, 1)])
        records, games = _outputs(results)
    assert gauntlet.pgn_dir(results) == os.path.join(d, "salmon-pr-1800-pgn")
    assert len(games) == 2 and sorted(r["pgn"] for r in records) == sorted(games)
    white, black = (games[r["pgn"]] for r in records)
    h = white.headers
    assert (h["White"], h["Black"], h["BlackElo"]) == ("SalmonPure", "Stockfish", "1800")
    assert "WhiteElo" not in h
    assert (h["WhiteTimeControl"], h["BlackTimeControl"]) == ("1s/move", "0.3s/move")
    assert (h["Result"], h["Termination"], h["Reason"]) == ("0-1", "normal", "checkmate")
    assert h["Round"] == "1" and h["Event"] == "SalmonChess gauntlet"
    assert [m.uci() for m in white.mainline_moves()] == ["f2f3", "e7e5", "g2g4", "d8h4"]
    h = black.headers
    assert (h["White"], h["Black"], h["WhiteElo"]) == ("Stockfish", "SalmonPure", "1800")
    assert "BlackElo" not in h and h["Result"] == "0-1" and h["Round"] == "2"
    assert h["WhiteTimeControl"] == "0.3s/move"
    assert [r["score"] for r in records] == [0.0, 1.0]

def test_adjudicated_pgn_has_the_adjudicated_result():
    for sans, cap, result, scores in ((_QUEEN_BLUNDER, 6, "0-1", [0.0, 1.0]),
                                      ("e4 e5", 2, "1/2-1/2", [0.5, 0.5])):
        with tempfile.TemporaryDirectory() as d:
            results = os.path.join(d, "r.jsonl")
            with _patched(sans, RESULTS=results, MAX_PLIES=cap, SALMON_TIME=None, SALMON_DEPTH=6):
                _work([(2000, 0), (2000, 1)])
            records, games = _outputs(results)
        assert [r["score"] for r in records] == scores
        for r in records:
            h = games[r["pgn"]].headers
            assert (h["Result"], h["Termination"]) == (result, "adjudication")
            assert h["Reason"] == "material at the %d-ply cap" % cap
            ours = "WhiteTimeControl" if r["salmon_white"] else "BlackTimeControl"
            assert h[ours] == "depth 6"

#A resumed run replays game indices (they come from a count): never overwrite
def test_replayed_game_index_keeps_both_pgns():
    with tempfile.TemporaryDirectory() as d:
        results = os.path.join(d, "r.jsonl")
        with _patched(_FOOLS_MATE, RESULTS=results):
            _work([(2000, 1)])
            first = os.listdir(gauntlet.pgn_dir(results))
            _work([(2000, 1)])
        records, games = _outputs(results)
    assert len(games) == 2 and records[0]["pgn"] == first[0] != records[1]["pgn"]

def test_h2h_writes_a_pgn_per_game():
    with tempfile.TemporaryDirectory() as d:
        results = os.path.join(d, "h2h_results.jsonl")
        with _patched(_FOOLS_MATE, H2H_RESULTS=results, SALMON_TIME="2"):
            gauntlet.h2h(2)
        records, games = _outputs(results)
    assert len(games) == 2
    first, second = (games[r["pgn"]].headers for r in records)
    assert (first["White"], first["Black"]) == ("Salmon", "SalmonNNUE")
    assert (second["White"], second["Black"]) == ("SalmonNNUE", "Salmon")
    assert first["Event"] == "SalmonChess h2h" and "WhiteElo" not in first
    assert first["WhiteTimeControl"] == first["BlackTimeControl"] == "2s/move"

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
