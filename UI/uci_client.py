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


def _score(kind, value):
    if kind not in ("cp", "mate"):
        raise ValueError(f"unknown score: {kind}")
    return {kind: int(value)}


#"share e2e4 62.0 cp 12 share d2d4 20.0 ...": our engines' candidate moves (see
#common.Reporter), since UCI has no field for shares.
def _shares(words):
    shares, i = [], 0
    while i < len(words) and words[i] == "share":
        move, percent, i = words[i + 1], float(words[i + 2]), i + 3
        score = None
        if i < len(words) and words[i] != "share":
            score, i = _score(words[i], words[i + 1]), i + 2
        shares.append((move, percent, score))
    return shares


#What the UI wants from an engine's "info" line, or None. Engines may print
#anything here, so a line that can't be read is skipped.
def parse_info(line):
    words = line.split()
    if not words or words[0] != "info":
        return None
    out = {}
    try:
        if words[1:2] == ["string"]:
            shares = _shares(words[2:])
            return {"shares": shares} if shares else None
        i = 1
        while i < len(words):
            key = words[i]
            if key in ("depth", "nodes", "nps", "time"):
                out["time_ms" if key == "time" else key] = int(words[i + 1])
                i += 2
            elif key == "score":
                out["score"] = _score(words[i + 1], words[i + 2])
                i += 3
            elif key == "pv":
                out["pv"] = words[i + 1:]
                break
            else:
                i += 1
    except (ValueError, IndexError):
        return None
    return out


class UCIClient:
    on_info = None              #set for the length of a bestmove call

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
                if self.on_info is not None and stripped.startswith("info "):
                    self._report(stripped)
                if stripped.startswith(prefix):
                    result["line"] = stripped
                    return

        t = threading.Thread(target=reader, daemon=True)
        t.start()
        t.join(timeout)
        if result["line"] is None:
            raise TimeoutError(f"engine did not respond with '{prefix}' within {timeout}s")
        return result["line"]

    def _report(self, line):
        try:
            info = parse_info(line)
            if info:
                self.on_info(info)
        except Exception:
            pass                #showing the search must never cost the move

    def set_option(self, name, value):
        self._send(f"setoption name {name} value {value}")

    #on_info, if given, hears each info line's contents as the engine thinks,
    #on the reading thread
    def bestmove(self, board, movetime_ms=1000, on_info=None):
        self._send(position_command(board))
        self.on_info = on_info
        try:
            self._send(f"go movetime {movetime_ms}")
            line = self._read_until_prefix(
                "bestmove ", timeout=self.read_timeout + movetime_ms / 1000)
        finally:
            self.on_info = None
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
