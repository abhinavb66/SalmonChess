#Play two versions of an engine against each other in fast games, to see whether a change
#makes it stronger. Needs git and a Rust toolchain.
#  python3 tools/match.py                              the working tree against main
#  python3 tools/match.py --old f65f070 --ms 40        ... against another commit, slower
#  python3 tools/match.py --engine Salmon.py           another engine (default DeepSalmon.py)
#  python3 tools/match.py --old . --new-net nets/deep_salmon_dev.npz       only a new net
#Each version is built from its own files and runs as its own UCI process, one game per
#core. Games come in pairs, from the same random balanced opening with either colour.
#The match stops as soon as the result is clear: "better" is a gain nearer to +15 Elo
#than to 0 (--bounds). If the change is worth exactly one of those, the verdict is wrong
#about 5% of the time. To measure the size of a gain, use --all: a match that stops
#early overstates it.

import argparse
import collections
import io
import math
import os
import random
import shutil
import subprocess
import sys
import tarfile
import threading
from concurrent.futures import ThreadPoolExecutor

import cozy_chess as cc

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import common

BUILDS = os.path.join(HERE, "rust", "target", "match")
NET_VARIABLES = ("SALMON_DEEP_NET", "SALMON_NNUE_NET")
OPENING_PLIES = 8
BALANCED = 80               #most that Salmon may prefer one side after the opening (cp)
MATE = 30000
DECIDED, DECIDED_PLIES = 600, 6         #both engines agree on the winner for this long
LEVEL, LEVEL_PLIES, LEVEL_FROM = 8, 16, 80      #... or that it is a draw, late in the game
MAX_PLIES = 400
ERROR_RATE = 0.05
MIN_PAIRS = 30              #before that, the spread of the results is unknown


#Results in half points for the new version, kept as pairs: the two games from one
#opening are not independent of each other
class Tally:
    def __init__(self):
        self.pairs, self.games = [0] * 5, [0] * 3

    def add(self, first, second):
        self.pairs[first + second] += 1
        self.games[first] += 1
        self.games[second] += 1

    #Mean score of a game, and the variance of a pair's mean
    def _score(self):
        n = sum(self.pairs)
        mean = sum(k * i / 4 for i, k in enumerate(self.pairs)) / n
        return mean, max(sum(k * (i / 4 - mean) ** 2 for i, k in enumerate(self.pairs)) / n, 1e-6)

    #(estimate, low, high): the 95% range
    def elo(self):
        mean, variance = self._score()
        error = 1.96 * math.sqrt(variance / sum(self.pairs))
        return tuple(_elo(p) for p in (mean, mean - error, mean + error))

    def __str__(self):
        losses, draws, wins = self.games
        return ("{:+.0f} Elo (95% range {:+.0f} to {:+.0f})".format(*self.elo())
                + f", {wins} wins, {draws} draws, {losses} losses")

    #Sequential probability ratio test between a gain of `low` and one of `high` Elo:
    #"better", "not better", or None while it could be either
    def verdict(self, low, high):
        n = sum(self.pairs)
        if n < MIN_PAIRS:
            return None
        mean, variance = self._score()
        a, b = (1 / (1 + 10 ** (-x / 400)) for x in (low, high))
        ratio = n * (b - a) * (2 * mean - a - b) / (2 * variance)
        limit = math.log((1 - ERROR_RATE) / ERROR_RATE)
        return "better" if ratio >= limit else "not better" if ratio <= -limit else None


def _elo(p):
    p = min(max(p, 0.001), 0.999)
    return 400 * math.log10(p / (1 - p))


#One version of an engine, playing over UCI
class Engine:
    def __init__(self, script, env=None):
        self.script, self.depths, self.moves = script, 0, 0
        self.process = subprocess.Popen([sys.executable, script], env=env, text=True,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self._ask("isready", "readyok")

    #The lines up to the one starting with `last`
    def _ask(self, command, last):
        lines = []
        try:
            self.process.stdin.write(command + "\n")
            self.process.stdin.flush()
            for line in self.process.stdout:
                lines.append(line.split())
                if line.startswith(last):
                    return lines
        except OSError:
            pass
        raise RuntimeError(f"{self.script} stopped at: {command}")

    #The move after `moves` from the start position, and its score in centipawns for the
    #side to move (None if the engine gave none)
    def go(self, moves, ms):
        position = "position startpos" + (" moves " + " ".join(moves) if moves else "")
        lines = self._ask(f"{position}\ngo movetime {ms}", "bestmove")
        score, depth = None, 0
        for line in lines:
            if "score" in line:
                kind, value = line[line.index("score") + 1:][:2]
                score = int(value) if kind == "cp" else MATE if int(value) > 0 else -MATE
            if "depth" in line:
                depth = int(line[line.index("depth") + 1])
        self.depths, self.moves = self.depths + depth, self.moves + 1
        return lines[-1][1], score

    #Mean depth reached
    def depth(self):
        return self.depths / max(self.moves, 1)

    def close(self):
        try:
            self.process.communicate("quit\n", timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            self.process.kill()
            self.process.wait()


#White's half points in a game that starts with `opening`
def play(white, black, opening, ms):
    board, moves, seen = cc.Board(), list(opening), collections.Counter()
    for move in moves:
        seen[board.hash()] += 1
        board.play(common.from_uci(board, move))
    ahead = behind = level = 0
    while True:
        whites_turn = board.side_to_move() == cc.Color.White
        end = common.terminal_result(board)
        if end == "loss":
            return 0 if whites_turn else 2
        seen[board.hash()] += 1
        if end or seen[board.hash()] == 3 or len(moves) >= MAX_PLIES:
            return 1
        move, score = (white if whites_turn else black).go(moves, ms)
        legal = [m for m in board.generate_moves() if common.to_uci(board, m) == move]
        if not legal:
            raise ValueError(f"illegal move {move} after {' '.join(moves)}")

        score = math.nan if score is None else score if whites_turn else -score
        ahead = ahead + 1 if score >= DECIDED else 0
        behind = behind + 1 if score <= -DECIDED else 0
        level = level + 1 if abs(score) <= LEVEL and len(moves) >= LEVEL_FROM else 0
        if ahead == DECIDED_PLIES or behind == DECIDED_PLIES or level == LEVEL_PLIES:
            return 2 if ahead == DECIDED_PLIES else 0 if behind == DECIDED_PLIES else 1
        moves.append(move)
        board.play(legal[0])


#The new version's half points with White, then with Black
def play_pair(new, old, opening, ms):
    return play(new, old, opening, ms), 2 - play(old, new, opening, ms)


#Random moves that leave the game about even by Salmon's search in `rust`
def opening(seed, rust):
    rng = random.Random(seed)
    while True:
        board, moves = cc.Board(), []
        while len(moves) < OPENING_PLIES and (legal := list(board.generate_moves())):
            move = rng.choice(legal)
            moves.append(common.to_uci(board, move))
            board.play(move)
        if not common.terminal_result(board):
            if abs(rust.search_classic(board.fen(), [], 6, 10.0)[1]) <= BALANCED:
                return moves


#The files of a commit, in a folder named after it
def export(ref):
    commit = subprocess.run(["git", "rev-parse", "--verify", ref + "^{commit}"], cwd=HERE,
                            check=True, stdout=subprocess.PIPE, text=True).stdout.strip()
    tree = os.path.join(BUILDS, commit[:12])
    if not os.path.isdir(tree):
        files = subprocess.run(["git", "archive", commit], cwd=HERE, check=True,
                               capture_output=True).stdout
        with tarfile.open(fileobj=io.BytesIO(files)) as tar:
            tar.extractall(tree + ".part", filter="data")
        os.rename(tree + ".part", tree)
    return tree


#Builds a commit, or "." for the working tree. Returns its folder and the environment to
#run it in.
def build(ref, net=None):
    tree = HERE if ref == "." else export(ref)
    modules = os.path.join(BUILDS, "working-tree") if ref == "." else os.path.join(tree, "built")
    if ref == "." or not os.path.isdir(modules):
        print("building", "the working tree" if ref == "." else f"{ref} ({os.path.basename(tree)})",
              flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps",
                        "--upgrade", "--target", modules, os.path.join(tree, "rust")], check=True)
        if ref != ".":          #a commit never changes, so what cargo keeps for next time can go
            shutil.rmtree(os.path.join(tree, "rust", "target"), ignore_errors=True)
    env = {k: v for k, v in os.environ.items() if k not in NET_VARIABLES}
    env["PYTHONPATH"] = modules
    if net:
        env.update(dict.fromkeys(NET_VARIABLES, os.path.abspath(net)))
    #an engine without its Rust build would quietly play much weaker
    subprocess.run([sys.executable, "-c", "import common; assert common.rust_extension()"],
                   cwd=tree, env=env, check=True)
    return tree, env


#Plays up to `pairs` pairs of games, one at a time in each worker, and returns the tally
#and both versions' mean depths. `start` gives a worker its [new, old] engines, `opening`
#the moves that open pair i. `bounds` is None to play them all.
def run(start, opening, ms, pairs, bounds, workers):
    tally, depths = Tally(), []
    lock, stop, numbers = threading.Lock(), threading.Event(), iter(range(pairs))

    def worker():
        engines = start()
        try:
            while not stop.is_set():
                with lock:
                    i = next(numbers, None)
                if i is None:
                    break
                result = play_pair(*engines, opening(i), ms)
                with lock:
                    if stop.is_set():
                        break
                    tally.add(*result)
                    if sum(tally.pairs) % 50 == 0:
                        print(tally, flush=True)
                    if bounds and tally.verdict(*bounds):
                        stop.set()
            depths.append([e.depth() for e in engines])
        except BaseException:
            stop.set()
            raise
        finally:
            for e in engines:
                e.close()

    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(worker) for _ in range(workers)]
        try:
            for job in jobs:
                job.result()
        except KeyboardInterrupt:
            stop.set()
            raise
    return tally, [sum(d) / len(d) for d in zip(*depths)]


def main():
    p = argparse.ArgumentParser(description="Play two versions of an engine against each other.")
    p.add_argument("--new", default=".", help="commit, or . for the working tree (default)")
    p.add_argument("--old", default="main", help="commit (default main), or . for the working tree")
    p.add_argument("--new-net", help="network file for the new version")
    p.add_argument("--old-net", help="network file for the old version")
    p.add_argument("--engine", default="DeepSalmon.py")
    p.add_argument("--ms", type=int, default=15, help="time per move (default 15)")
    p.add_argument("--games", type=int, default=1000, help="at most this many (default 1000)")
    p.add_argument("--bounds", type=float, nargs=2, default=(0, 15), metavar="ELO")
    p.add_argument("--all", action="store_true", help="play every game, however clear the result")
    p.add_argument("--workers", type=int, default=os.cpu_count(), help="games at once")
    p.add_argument("--seed", type=int, default=1, help="another seed plays other openings")
    a = p.parse_args()

    versions = [build(a.new, a.new_net), build(a.old, a.old_net)]
    sys.path.insert(0, versions[0][1]["PYTHONPATH"])
    rust = common.rust_extension()
    tally, (new, old) = run(
        lambda: [Engine(os.path.join(tree, a.engine), env) for tree, env in versions],
        lambda i: opening(a.seed * 1_000_003 + i, rust),
        a.ms, max(1, a.games // 2), None if a.all else a.bounds, a.workers)
    names = [("working tree" if ref == "." else ref) + (f" with {net}" if net else "")
             for ref, net in ((a.new, a.new_net), (a.old, a.old_net))]
    print(f"\n{a.engine}, {names[0]} against {names[1]}, {a.ms} ms a move")
    print(tally)
    print(f"mean depth {new:.1f} against {old:.1f}")
    print(f"verdict: {tally.verdict(*a.bounds) or 'unclear'}")


if __name__ == "__main__":
    main()
