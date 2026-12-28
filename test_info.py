#Live search reporting: the UCI "info" lines every engine prints while it
#thinks. Reporting must never change a search or lose a move. Rust cases skip
#when the extension is not built.
#Runnable with pytest, or directly: `python test_info.py`

import math
import os
import subprocess
import sys

import chess
import chess.engine
import cozy_chess as cc

import SalmonPolicy
import common
import minimax
import rust_minimax
from nnue import alphabeta, mcts, network, rust_alphabeta, rust_engine
from test_rust_alphabeta import dyadic_net

HERE = os.path.dirname(os.path.abspath(__file__))
_NET = network.make_random_net(0)

KIWIPETE = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
CASTLING = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
MATE_IN_1 = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"
MATE_IN_2 = "7k/8/5K2/8/8/8/8/6R1 w - - 0 1"


def collect():
    got = []
    return got, lambda **report: got.append(report)


def assert_legal_line(fen, pv):
    board = chess.Board(fen)
    for u in pv:
        move = chess.Move.from_uci(u)
        assert move in board.legal_moves, (fen, pv, u)
        board.push(move)


def alphabeta_searches():
    net = dyadic_net()
    out = [("salmon python", lambda b, **kw: minimax.bestMove(b, time=math.inf, **kw),
            lambda: minimax.nodes),
           ("pure python", lambda b, **kw: alphabeta.bestMove(b, time=math.inf, net=net, **kw),
            lambda: alphabeta.nodes)]
    if rust_minimax.AVAILABLE:
        out.append(("salmon rust", lambda b, **kw: rust_minimax.bestMove(b, time=math.inf, **kw),
                    lambda: rust_minimax.nodes))
    if rust_alphabeta.AVAILABLE:
        engine = rust_engine.make_engine(net, quant=False, tree_reuse=False)
        out.append(("pure rust",
                    lambda b, **kw: rust_alphabeta.bestMove(b, time=math.inf, engine=engine, **kw),
                    lambda: rust_alphabeta.nodes))
    return out


def mcts_searches():
    out = [("python", lambda b, **kw: mcts.bestMove(b, time=math.inf, net=_NET, **kw),
            lambda: mcts.nodes)]
    if rust_engine.AVAILABLE:
        engine = rust_engine.make_engine(_NET, quant=False, tree_reuse=False)
        out.append(("rust",
                    lambda b, **kw: rust_engine.bestMove(b, time=math.inf, engine=engine, **kw),
                    lambda: rust_engine.nodes))
    return out


def test_uci_score():
    mate = minimax.MATE
    cases = {34: "cp 34", -250: "cp -250", mate - 1: "mate 1", mate - 3: "mate 2",
             -(mate - 2): "mate -1", -(mate - 4): "mate -2"}
    for score, text in cases.items():
        assert common.uci_score(score) == text, (score, common.uci_score(score))
    assert common.value_score(0.0) == "cp 0"
    assert common.value_score(0.5) == "cp 439" and common.value_score(-0.5) == "cp -439"
    assert common.value_score(1.0) == "cp 10000" and common.value_score(-1.0) == "cp -10000"


def test_reporter_lines():
    lines = []
    report = common.Reporter(write=lines.append)
    report(depth=3, score="cp 12", nodes=500, pv=["e2e4", "e7e5"])
    words = lines[0].split()
    assert words[:6] == ["info", "depth", "3", "score", "cp", "12"], lines
    assert words[6:8] == ["nodes", "500"] and words[8] == "nps" and words[10] == "time"
    assert words[12:] == ["pv", "e2e4", "e7e5"] and len(lines) == 1
    report(nodes=800, pv=["d2d4"], shares=[("d2d4", 62.04, "cp 5"), ("e2e4", 30.0, None)])
    assert lines[1].startswith("info nodes 800 nps ")
    assert lines[2] == "info string share d2d4 62.0 cp 5 share e2e4 30.0"


def test_alphabeta_reports_each_depth_without_changing_the_search():
    for name, search, nodes in alphabeta_searches():
        for fen in (KIWIPETE, CASTLING):
            board = cc.Board.from_fen(fen)
            plain = search(board, depth=3), nodes()
            got, info = collect()
            assert (search(board, depth=3, info=info), nodes()) == plain, (name, fen)
            assert [r["depth"] for r in got] == [1, 2, 3], (name, got)
            assert got[-1]["pv"][0] == plain[0] and got[-1]["nodes"] == plain[1], (name, got)
            assert len(got[-1]["pv"]) >= 2, (name, got)
            for r in got:
                assert_legal_line(fen, r["pv"])
                assert r["score"].split()[0] in ("cp", "mate")


def test_forced_mates_are_reported_as_mate():
    for name, search, _ in alphabeta_searches():
        for fen, text in ((MATE_IN_1, "mate 1"), (MATE_IN_2, "mate 2")):
            got, info = collect()
            move = search(cc.Board.from_fen(fen), depth=6, info=info)
            assert got[-1]["score"] == text and got[-1]["pv"][0] == move, (name, got[-1])
    for name, search, _ in mcts_searches():
        got, info = collect()
        move = search(cc.Board.from_fen(MATE_IN_1), max_sims=3000, info=info)
        assert got[-1]["score"] == "mate 1" and got[-1]["pv"] == [move], (name, got[-1])


def test_python_and_rust_report_the_same_alphabeta_search():
    by_name = {name: search for name, search, _ in alphabeta_searches()}
    for kind in ("salmon", "pure"):
        if f"{kind} rust" not in by_name:
            continue
        for fen in (KIWIPETE, CASTLING, MATE_IN_2):
            seen = []
            for language in ("python", "rust"):
                got, info = collect()
                by_name[f"{kind} {language}"](cc.Board.from_fen(fen), depth=4, info=info)
                seen.append([(r["depth"], r["score"], r["nodes"], list(r["pv"])) for r in got])
            assert seen[0] == seen[1], (kind, fen, seen)


def test_mcts_reports_shares_without_changing_the_search():
    finals = []
    for name, search, nodes in mcts_searches():
        board = cc.Board.from_fen(KIWIPETE)
        plain = search(board, max_sims=600), nodes()
        got, info = collect()
        assert (search(board, max_sims=600, info=info), nodes()) == plain, name
        last = got[-1]
        assert last["nodes"] == 600 and last["pv"][0] == plain[0], (name, last)
        assert_legal_line(KIWIPETE, last["pv"])
        shares = last["shares"]
        assert shares[0][0] == plain[0] and 1 < len(shares) <= 5, (name, shares)
        percents = [p for _, p, _ in shares]
        assert percents == sorted(percents, reverse=True) and sum(percents) <= 100.001
        assert all(s.split()[0] in ("cp", "mate") for _, _, s in shares)
        finals.append([(u, round(p, 6), s) for u, p, s in shares] + list(last["pv"]))
    assert len(set(map(str, finals))) == 1, finals


def test_mcts_reports_a_few_times_a_second():
    for name, search, nodes in mcts_searches():
        got, info = collect()
        mcts_time = 0.7
        if name == "python":
            mcts.bestMove(cc.Board(), time=mcts_time, net=_NET, info=info)
        else:
            engine = rust_engine.make_engine(_NET, tree_reuse=False)
            rust_engine.bestMove(cc.Board(), time=mcts_time, engine=engine, info=info)
        assert 2 <= len(got) <= 6, (name, len(got))
        assert [r["nodes"] for r in got] == sorted(r["nodes"] for r in got)


def test_a_failing_report_does_not_lose_the_move():
    def broken(**report):
        raise RuntimeError("boom")

    board = cc.Board.from_fen(KIWIPETE)
    for name, search, _ in alphabeta_searches():
        assert search(board, depth=3, info=broken) == search(board, depth=3), name
    for name, search, _ in mcts_searches():
        assert search(board, max_sims=300, info=broken) == search(board, max_sims=300), name


def test_policy_reports_its_probabilities():
    got, info = collect()
    board = cc.Board.from_fen(KIWIPETE)
    move = SalmonPolicy.bestMove(board, net=_NET, info=info)
    assert move == SalmonPolicy.bestMove(board, net=_NET)
    (report,) = got
    assert report["pv"] == [move] and report["shares"][0][0] == move
    assert report.get("score") is None and len(report["shares"]) == 5


ENGINES = ["Salmon.py", "SalmonNNUE.py", "SalmonNNUEPure.py", "SalmonPolicy.py"]
PYTHON_ONLY = {"SALMON_ENGINE": "python", "SALMON_NNUE_ENGINE": "python",
               "SALMON_NNUE_PURE_ENGINE": "python"}


#Over real UCI: python-chess reads score and pv, and nothing about a search
#follows its bestmove (the line after it is the answer to the next isready)
def test_engines_over_uci():
    for script in ENGINES:
        for extra in ({}, PYTHON_ONLY):
            command = [sys.executable, "-u", os.path.join(HERE, script)]
            env = {**os.environ, **extra}
            with chess.engine.SimpleEngine.popen_uci(command, env=env) as engine:
                board = chess.Board(CASTLING)
                out = engine.analyse(board, chess.engine.Limit(time=0.5))
                assert out["pv"][0] in board.legal_moves, (script, extra, out)
                if script != "SalmonPolicy.py":
                    assert isinstance(out["score"], chess.engine.PovScore), (script, out)
                    assert out["nodes"] > 0 and out["nps"] > 0, (script, out)
            proc = subprocess.run(
                command, env=env, capture_output=True, text=True, timeout=60,
                input=f"uci\nposition fen {KIWIPETE}\ngo movetime 300\nisready\nquit\n")
            lines = proc.stdout.splitlines()
            best = next(i for i, line in enumerate(lines) if line.startswith("bestmove "))
            assert any(line.startswith("info ") and " pv " in line for line in lines[:best]), lines
            assert lines[best + 1:] == ["readyok"], (script, extra, lines[best:])


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"ok {name}")
    print(f"{len(tests)} passed")
