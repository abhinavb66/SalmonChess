"""Thin UCI subprocess client for driving Salmon.py from the web UI."""

import os
import subprocess
import sys
import threading

import chess


ENGINE_PATH = os.path.join(os.path.dirname(__file__), "..", "Salmon.py")


#The start plus the moves, not the current FEN, so the engine knows which
#positions have occurred. move_stack, unlike the text a client posted, always
#spells castling e1g1, the only form the engines parse.
def position_command(board):
    start = board.root().fen()
    cmd = "position startpos" if start == chess.STARTING_FEN else f"position fen {start}"
    if board.move_stack:
        cmd += " moves " + " ".join(m.uci() for m in board.move_stack)
    return cmd


class UCIClient:
    def __init__(self, cmd=None, read_timeout=10.0):
        if cmd is None:
            cmd = [sys.executable, "-u", os.path.abspath(ENGINE_PATH)]
        self.read_timeout = read_timeout
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        try:
            self._send("uci")
            self._read_until_prefix("uciok")
            self._send("isready")
            self._read_until_prefix("readyok")
        except BaseException:
            #the caller never gets this object, so nobody else can stop the process
            self.proc.kill()
            self.proc.wait()
            raise

    def _send(self, line):
        if self.proc.poll() is not None:
            raise RuntimeError("engine process has exited")
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def _read_until_prefix(self, prefix, timeout=None):
        timeout = timeout or self.read_timeout
        result = {"line": None}

        def reader():
            for raw in self.proc.stdout:
                stripped = raw.strip()
                if stripped.startswith(prefix):
                    result["line"] = stripped
                    return

        t = threading.Thread(target=reader, daemon=True)
        t.start()
        t.join(timeout)
        if result["line"] is None:
            raise TimeoutError(f"engine did not respond with '{prefix}' within {timeout}s")
        return result["line"]

    def set_option(self, name, value):
        self._send(f"setoption name {name} value {value}")

    def bestmove(self, board, movetime_ms=1000):
        self._send(position_command(board))
        self._send(f"go movetime {movetime_ms}")
        line = self._read_until_prefix("bestmove ", timeout=self.read_timeout + movetime_ms / 1000)
        parts = line.split()
        return parts[1] if len(parts) >= 2 else None

    def quit(self):
        try:
            if self.proc.poll() is None:
                self._send("quit")
                self.proc.wait(timeout=2.0)
        except Exception:
            pass
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
