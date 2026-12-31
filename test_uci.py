#UCI smoke tests: drive each engine entry point as a subprocess the way a real
#GUI (or UI/uci_client.py) would, and check the minimal UCI contract.
#Runnable with pytest, or directly: `python test_uci.py`

import os
import subprocess
import sys
import time

import chess
import cozy_chess as cc

import common

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "UI"))
from uci_client import UCIClient  # noqa: E402

#Entry points under test: (script, expected id-name prefix). SalmonNNUE runs
#on its random-net fallback here (SALMON_NNUE_NET is not required), so the
#suite never depends on the trained artifact.
ENGINES = [
    ("Salmon.py", "Salmon"),
    ("SalmonNNUE.py", "SalmonNNUE"),
    ("SalmonNNUEPure.py", "SalmonNNUEPure"),
    ("SalmonPolicy.py", "SalmonPolicy"),
    ("DeepSalmon.py", "DeepSalmon"),
]


class _Engine:
    def __init__(self, script, extra_env=None):
        env = dict(os.environ)
        if extra_env:
            env.update(extra_env)
        self.proc = subprocess.Popen(
            [sys.executable, "-u", os.path.join(HERE, script)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            bufsize=1, env=env)

    def send(self, line):
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def read_until(self, prefix, timeout=15.0):
        end = time.monotonic() + timeout
        lines = []
        while time.monotonic() < end:
            line = self.proc.stdout.readline().strip()
            lines.append(line)
            if line.startswith(prefix):
                return line, lines
        raise AssertionError(f"no '{prefix}' within {timeout}s; got {lines[-5:]}")

    def quit(self):
        try:
            self.send("quit")
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def _smoke(script, name_prefix, extra_env=None):
    eng = _Engine(script, extra_env)
    try:
        eng.send("uci")
        line, lines = eng.read_until("uciok")
        assert any(l.startswith("id name " + name_prefix) for l in lines), lines

        eng.send("isready")
        eng.read_until("readyok")

        #startpos with moves -> legal bestmove in the resulting position
        eng.send("position startpos moves e2e4 e7e5")
        eng.send("go movetime 300")
        line, _ = eng.read_until("bestmove")
        move = line.split()[1]
        board = cc.Board()
        board.play(common.from_uci(board, "e2e4"))
        board.play(common.from_uci(board, "e7e5"))
        legal = {common.to_uci(board, m) for m in board.generate_moves()}
        assert move in legal, f"{script}: bestmove {move} not legal"

        #fen position -> legal bestmove
        fen = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR b KQkq - 0 1"
        eng.send(f"position fen {fen}")
        eng.send("go movetime 300")
        line, _ = eng.read_until("bestmove")
        move = line.split()[1]
        board = cc.Board.from_fen(fen)
        legal = {common.to_uci(board, m) for m in board.generate_moves()}
        assert move in legal, f"{script}: bestmove {move} not legal in fen pos"
    finally:
        eng.quit()
    assert eng.proc.poll() is not None, f"{script}: did not exit on quit"


def test_uci_smoke():
    for script, name_prefix in ENGINES:
        _smoke(script, name_prefix)


#Keep the pure-Python backends covered even when the Rust extension is
#installed (every engine that searches prefers Rust otherwise).
def test_uci_smoke_python_backend():
    _smoke("Salmon.py", "Salmon", extra_env={"SALMON_ENGINE": "python"})
    _smoke("SalmonNNUE.py", "SalmonNNUE", extra_env={"SALMON_NNUE_ENGINE": "python"})
    _smoke("SalmonNNUEPure.py", "SalmonNNUEPure", extra_env={"SALMON_NNUE_PURE_ENGINE": "python"})
    _smoke("DeepSalmon.py", "DeepSalmon", extra_env={"SALMON_DEEP_ENGINE": "python"})


#A game through the web UI's own client: every engine must parse the move list
#python-chess produces, including castling, en passant and promotion.
def test_ui_client_move_list():
    board = chess.Board()
    for u in ("e2e4 g8f6 e4e5 d7d5 e5d6 e7e6 d6c7 f8e7 g1f3 e8g8 "
              "c7b8n a8b8 f1e2 b7b6 e1g1").split():
        move = chess.Move.from_uci(u)
        assert move in board.legal_moves, u
        board.push(move)
    queenside = chess.Board("r3k3/3p3P/8/8/8/8/3P2p1/R3K3 w Qq - 0 1")
    for u in "e1c1 e8c8 h7h8q d8h8 d1e1 g2g1r".split():
        move = chess.Move.from_uci(u)
        assert move in queenside.legal_moves, u
        queenside.push(move)
    for script, _ in ENGINES:
        eng = UCIClient(cmd=[sys.executable, "-u", os.path.join(HERE, script)])
        sent = []
        send = eng._send
        eng._send = lambda line: (sent.append(line), send(line))
        try:
            for game in (board, queenside):
                got = []
                move = eng.bestmove(game, movetime_ms=100, on_info=got.append)
                assert chess.Move.from_uci(move) in game.legal_moves, (script, move)
                assert any(i.get("pv", [None])[0] == move for i in got), (script, move, got)
            assert [l.split()[1] for l in sent if l.startswith("position")] == ["startpos", "fen"]
            assert all(" moves " in l for l in sent if l.startswith("position"))
        finally:
            eng.quit()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL  {t.__name__}: {e}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    raise SystemExit(1 if failures else 0)
