import contextlib
import io
import json
import math
import os
import queue
import sys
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
    settings.setdefault("load_openings", lambda path: [("Start", [])])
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
    for t in tasks + [None]:  #run() ends each worker's tasks with None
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
        with _patched(_FOOLS_MATE, RESULTS=results, ENGINE_SCRIPT="/x/engine/SalmonNNUEPure.py",
                      SALMON_TIME="1.0", SF_TIME=0.3):
            _work([(1800, 0), (1800, 1)])
        records, games = _outputs(results)
    assert gauntlet.pgn_dir(results) == os.path.join(d, "salmon-pr-1800-pgn")
    assert len(games) == 2 and sorted(r["pgn"] for r in records) == sorted(games)
    white, black = (games[r["pgn"]] for r in records)
    h = white.headers
    assert (h["White"], h["Black"], h["BlackElo"]) == ("SalmonNNUEPure", "Stockfish", "1800")
    assert "WhiteElo" not in h
    assert (h["WhiteTimeControl"], h["BlackTimeControl"]) == ("1s/move", "0.3s/move")
    assert (h["Result"], h["Termination"], h["Reason"]) == ("0-1", "normal", "checkmate")
    assert h["Round"] == "1" and h["Event"] == "SalmonChess gauntlet"
    assert [m.uci() for m in white.mainline_moves()] == ["f2f3", "e7e5", "g2g4", "d8h4"]
    h = black.headers
    assert (h["White"], h["Black"], h["WhiteElo"]) == ("Stockfish", "SalmonNNUEPure", "1800")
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

#run() with threads for processes: the same on every platform, and patchable
class _Queue(queue.Queue):
    def cancel_join_thread(self):
        pass

class _Threads:
    Queue = _Queue
    Lock = threading.Lock

    def __init__(self, on_start):
        outer = on_start

        class Process(threading.Thread):
            exitcode = 0

            def __init__(self, target, args):
                super().__init__()
                self.job = (target, args)

            def run(self):
                target, args = self.job
                try:
                    target(*args)
                except _Killed:
                    self.exitcode = 1

            def start(self):
                super().start()
                outer()

        self.Process = Process

class _Killed(Exception):
    pass

def _fake_game(salmon, stockfish, salmon_white, salmon_limit, sf_limit, opening):
    board = chess.Board()
    for move in opening:
        board.push(move)
    return 0.5, board.ply(), "adjudicated", board

#Run with three workers in which the first game never finishes, though the
#games after it do; then resume. Returns the records after each run.
def _interrupted_then_resumed(results, games):
    first_started, others_done = threading.Event(), threading.Event()
    calls = []

    def stuck_first(*args):
        calls.append(1)
        if len(calls) == 1:
            first_started.set()
            assert others_done.wait(10)
            raise _Killed
        if len(calls) == games:
            others_done.set()
        return _fake_game(*args)

    def records():
        with open(results) as f:
            return [json.loads(l) for l in f]

    settings = dict(RESULTS=results, ANCHORS=[2000], GAMES_PER_ANCHOR=games, WORKERS=3,
                    load_openings=lambda path: _TWO_OPENINGS)
    with _patched("", play_game=stuck_first, mp=_Threads(lambda: first_started.wait(10)), **settings):
        try:
            gauntlet.run()
        except SystemExit:
            pass
        else:
            raise AssertionError("an unfinished game must fail the run")
    interrupted = records()
    with _patched("", play_game=_fake_game, mp=_Threads(lambda: None), **settings):
        gauntlet.run()
    return interrupted, records()

def test_resume_plays_the_missing_game():
    with tempfile.TemporaryDirectory() as d:
        before, after = _interrupted_then_resumed(os.path.join(d, "r.jsonl"), 6)
    assert sorted(r["game"] for r in before) == [1, 2, 3, 4, 5]
    assert sorted(r["game"] for r in after) == [0, 1, 2, 3, 4, 5]
    assert all(r["salmon_white"] == (r["game"] % 2 == 0) for r in after)
    assert all(r["opening"] == _TWO_OPENINGS[r["game"] // 2 % 2][0] for r in after)

#Files from before the index was recorded: each record takes a slot of its colour
def test_resume_of_records_without_an_index():
    w, b = {"anchor": 2000, "salmon_white": True}, {"anchor": 2000, "salmon_white": False}
    assert gauntlet.done_games([b, b, w]) == {2000: {0, 1, 3}}
    indexed = {"anchor": 2000, "salmon_white": True, "game": 0}
    assert gauntlet.done_games([w, indexed]) == {2000: {0, 2}}
    assert gauntlet.pending({2000: {0, 1, 3}}, [2000], 5) == [(2000, 2), (2000, 4)]

def _moves(sans):
    board = chess.Board()
    return [board.push_san(s) for s in sans.split()]

_TWO_OPENINGS = [("King's pawn", _moves("e4 e5")), ("Queen's pawn", _moves("d4 d5"))]

def test_committed_openings_are_varied_and_distinct():
    openings = gauntlet.load_openings(gauntlet.OPENINGS_FILE)  #raises on an illegal move
    assert len(openings) >= 20  #a CI job: 40 games, each opening with both colours
    ends = []
    for name, moves in openings:
        board = chess.Board()
        for m in moves:
            board.push(m)
        assert len(moves) == 8 and not board.is_game_over(), name
        ends.append(board.epd())  #position without move counters, so transpositions match
    assert len(set(ends)) == len(ends)
    assert len({name for name, _ in openings}) == len(openings)

def test_each_opening_is_played_with_both_colours_then_repeats():
    with tempfile.TemporaryDirectory() as d:
        results = os.path.join(d, "r.jsonl")
        #each engine's script continues from whichever opening it was given
        class Knights(_Scripted):
            def play(self, board, limit):
                assert len(board.move_stack) == board.ply()  #the history goes to the engine
                return chess.engine.PlayResult(
                    board.parse_san(["Nf3", "Nc6"][board.ply() - 2]), None)
        with _patched("", RESULTS=results, MAX_PLIES=4, load_openings=lambda path: _TWO_OPENINGS):
            chess.engine.SimpleEngine.popen_uci = lambda cmd: Knights("")
            _work([(2000, g) for g in range(6)])
        records, games = _outputs(results)
    names = ["King's pawn", "Queen's pawn"]
    assert [r["opening"] for r in records] == [names[i] for i in (0, 0, 1, 1, 0, 0)]
    assert [r["salmon_white"] for r in records] == [True, False] * 3
    for r in records:
        game = games[r["pgn"]]
        assert game.headers["Opening"] == r["opening"]
        opening = dict(_TWO_OPENINGS)[r["opening"]]
        assert list(game.mainline_moves())[:2] == opening
        nodes = list(game.mainline())
        assert [n.comment for n in nodes] == ["", "end of opening", "", ""]

def test_run_says_when_openings_repeat():
    for games, note in ((4, False), (5, True)):
        with tempfile.TemporaryDirectory() as d:
            out = io.StringIO()
            with _patched("", RESULTS=os.path.join(d, "r.jsonl"), ANCHORS=[2000],
                          GAMES_PER_ANCHOR=games, WORKERS=1, play_game=_fake_game,
                          mp=_Threads(lambda: None), load_openings=lambda path: _TWO_OPENINGS):
                with contextlib.redirect_stdout(out):
                    gauntlet.run()
        assert ("openings repeat" in out.getvalue()) == note, games

def test_h2h_pairs_openings_with_colours():
    with tempfile.TemporaryDirectory() as d:
        results = os.path.join(d, "h.jsonl")
        with _patched("", H2H_RESULTS=results, play_game=_fake_game,
                      load_openings=lambda path: _TWO_OPENINGS):
            gauntlet.h2h(4)
        records, _ = _outputs(results)
    assert [(r["opening"][0], r["a_white"]) for r in records] == [
        ("K", True), ("K", False), ("Q", True), ("Q", False)]

#A UCI engine that logs what python-chess's driver sends it
_LOGGING_ENGINE = """
import sys
for line in sys.stdin:
    with open(sys.argv[1], "a") as f:
        f.write(line)
    cmd = line.split()[0]
    if cmd == "uci": print("uciok", flush=True)
    elif cmd == "isready": print("readyok", flush=True)
    elif cmd == "go": print("bestmove h2h3", flush=True)
    elif cmd == "quit": break
"""

def test_engines_receive_the_opening_as_history():
    name, moves = gauntlet.load_openings(gauntlet.OPENINGS_FILE)[0]
    with tempfile.TemporaryDirectory() as d:
        script, log = os.path.join(d, "engine.py"), os.path.join(d, "log")
        with open(script, "w") as f:
            f.write(_LOGGING_ENGINE)
        engine = chess.engine.SimpleEngine.popen_uci([sys.executable, script, log])
        try:
            limit = chess.engine.Limit(time=0.1)
            with _patched("", MAX_PLIES=len(moves) + 1):
                gauntlet.play_game(engine, engine, True, limit, limit, moves)
        finally:
            engine.quit()
        with open(log) as f:
            sent = f.read().splitlines()
    assert "position startpos moves " + " ".join(m.uci() for m in moves) in sent

#A multiprocessing queue's get_nowait also raises Empty while tasks are left:
#when another worker holds its read lock, or the feeder hasn't written them yet
class _ContendedQueue(_Queue):
    def get_nowait(self):
        raise queue.Empty

def test_workers_dont_quit_on_a_momentarily_empty_queue():
    with tempfile.TemporaryDirectory() as d:
        results = os.path.join(d, "r.jsonl")
        threads = _Threads(lambda: None)
        threads.Queue = _ContendedQueue
        with _patched("", RESULTS=results, ANCHORS=[2000], GAMES_PER_ANCHOR=6, WORKERS=2,
                      play_game=_fake_game, mp=threads):
            gauntlet.run()  #exits 1 if a game went unplayed
        with open(results) as f:
            assert sorted(json.loads(l)["game"] for l in f) == list(range(6))

def test_run_fails_without_hanging_when_every_worker_crashes():
    def crash(*args):
        raise _Killed

    with tempfile.TemporaryDirectory() as d:
        threads = _Threads(lambda: None)
        threads.Queue = _ContendedQueue
        with _patched("", RESULTS=os.path.join(d, "r.jsonl"), ANCHORS=[2000],
                      GAMES_PER_ANCHOR=6, WORKERS=2, play_game=crash, mp=threads):
            try:
                gauntlet.run()
            except SystemExit as e:
                assert e.code == 1
            else:
                raise AssertionError("unplayed games must fail the run")

#An engine left running has a non-daemon thread in python-chess, which keeps a
#crashed worker alive, so run() waits for it forever
def test_worker_quits_the_engine_it_started_if_the_other_fails():
    opened, quits = [], []

    class Engine(_Scripted):
        def quit(self):
            quits.append(1)

    def popen(cmd):
        if opened:
            raise FileNotFoundError(cmd)
        opened.append(cmd)
        return Engine("")

    with _patched(""):
        chess.engine.SimpleEngine.popen_uci = popen
        try:
            _work([(2000, 0)])
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("a worker without Stockfish must crash")
    assert opened and quits == [1]

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
