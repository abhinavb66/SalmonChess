#Tests for tools/match.py: when a match stops and what it reports, how games end, the
#openings, and a real engine over UCI. Runnable with pytest, or directly:
#`python test_match.py`

import os
import random
import subprocess
import sys
import time

import cozy_chess as cc

import common
from tools import match

HERE = os.path.dirname(os.path.abspath(__file__))
SHUFFLE = ["g1f3", "g8f6", "f3g1", "f6g8"]
BLACK_WINS = ["f2f3", "e7e5", "g2g4", "d8h4"]
WHITE_WINS = ["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"]


#Plays the listed moves, claiming the same score each time
class Scripted:
    def __init__(self, moves, score=0):
        self.moves, self.score = iter(moves), score

    def go(self, moves, ms):
        return next(self.moves), self.score


def _play(moves, white_score=0, black_score=0):
    return match.play(Scripted(moves[::2], white_score), Scripted(moves[1::2], black_score), [], 1)


def test_elo_and_its_range():
    tally = match.Tally()
    for points, pairs in enumerate((10, 20, 40, 20, 10)):
        for _ in range(pairs):
            tally.add(min(points, 2), max(points - 2, 0))
    assert [round(x) for x in tally.elo()] == [0, -37, 37]
    assert tally.games == [80, 40, 80]      #losses, draws, wins

    ahead = match.Tally()
    for points in (2, 3, 3, 4) * 10:
        ahead.add(min(points, 2), max(points - 2, 0))
    assert round(ahead.elo()[0]) == 191     #75%


#Simulated matches between versions that really are this far apart
def _verdicts(elo, matches=100, pairs=1500):
    rng, p = random.Random(1), 1 / (1 + 10 ** (-elo / 400))
    out = []
    for _ in range(matches):
        tally = match.Tally()
        for _ in range(pairs):
            tally.add(*rng.choices((0, 1, 2), (0.75 - p, 0.5, p - 0.25), k=2))
            if tally.verdict(0, 15):
                break
        out.append(tally.verdict(0, 15))
    return out


#Both kinds of mistake are held to about 5%
def test_verdicts_are_rarely_wrong():
    assert _verdicts(0).count("better") <= 12
    assert _verdicts(15).count("not better") <= 12
    assert _verdicts(60) == ["better"] * 100
    assert _verdicts(-60) == ["not better"] * 100


def test_no_verdict_from_a_few_games():
    tally = match.Tally()
    for _ in range(5):
        tally.add(2, 2)
    assert tally.verdict(0, 15) is None


def test_games_end_by_the_rules():
    assert _play(BLACK_WINS) == 0
    assert _play(WHITE_WINS) == 2
    assert _play(SHUFFLE * 2) == 1          #the start position for the third time


#Only when both engines say so, move after move
def test_decided_games_are_cut_short():
    assert _play(SHUFFLE * 2, 700, -700) == 2
    assert _play(SHUFFLE * 2, -700, 700) == 0
    assert _play(SHUFFLE * 2, 700, 700) == 1
    assert _play(SHUFFLE * 2, None, None) == 1


def test_an_illegal_move_is_an_error():
    try:
        _play(["e2e5"])
    except Exception as e:
        assert "e2e5" in str(e)
    else:
        raise AssertionError("played on")


#The new version has White in one game and Black in the other
def test_a_pair_swaps_the_colours():
    whites, blacks = BLACK_WINS[::2], BLACK_WINS[1::2]
    new, old = Scripted(whites + blacks), Scripted(blacks + whites)
    assert match.play_pair(new, old, [], 1) == (0, 2)


#Two engines that follow a mating line, so that the new one always wins. `delay` makes
#its games last longer than another worker's
class Following:
    def __init__(self, line_as_white, shared, delay=0):
        self.line_as_white, self.shared, self.delay = line_as_white, shared, delay
        self.closed = False

    def go(self, moves, ms):
        time.sleep(self.delay)
        if not moves:
            self.shared["line"] = self.line_as_white
        return self.shared["line"][len(moves)], None

    def depth(self):
        return 3

    def close(self):
        self.closed = True


def _run(pairs, bounds, delays=(0, 0)):
    engines, delays = [], list(delays)
    workers = len(delays)

    def start():
        shared, delay = {}, delays.pop()
        engines.append([Following(WHITE_WINS, shared, delay), Following(BLACK_WINS, shared, delay)])
        return engines[-1]

    try:
        return match.run(start, lambda i: [], 1, pairs, bounds, workers)
    finally:
        assert len(engines) == workers and all(e.closed for pair in engines for e in pair)


def test_every_game_counts():
    tally, depths = _run(12, None, delays=(0, 0.01, 0.03))
    assert tally.pairs == [0, 0, 0, 0, 12] and depths == [3, 3]


def test_stops_once_the_result_is_clear():
    tally, _ = _run(500, (0, 15))
    assert sum(tally.pairs) == match.MIN_PAIRS


#An engine that fails ends the match for every worker
def test_a_failure_ends_the_match():
    played = match.play_pair
    match.play_pair = lambda *args: 1 / 0
    try:
        _run(10 ** 9, None)
    except ZeroDivisionError:
        pass
    else:
        raise AssertionError("no error")
    finally:
        match.play_pair = played


def test_openings_are_balanced_and_repeatable():
    rust = common.rust_extension()
    if rust is None:
        return print("  (salmon_nnue_rs not built - skipped)")
    openings = [match.opening(seed, rust) for seed in range(20)]
    assert openings == [match.opening(seed, rust) for seed in range(20)]
    assert len(set(map(tuple, openings))) == 20
    for moves in openings:
        board = cc.Board()
        for move in moves:
            board.play(common.from_uci(board, move))
        assert len(moves) == match.OPENING_PLIES and list(board.generate_moves())
        assert abs(rust.search_classic(board.fen(), [], 6, 10.0)[1]) <= match.BALANCED


def test_plays_a_real_engine():
    engine = match.Engine(os.path.join(HERE, "Salmon.py"))
    try:
        move, score = engine.go(["e2e4"], 500)
        board = cc.Board()
        board.play(common.from_uci(board, "e2e4"))
        assert move in [common.to_uci(board, m) for m in board.generate_moves()]
        assert abs(score) < 300 and engine.depth() >= 1
        assert engine.go(BLACK_WINS[:3], 500) == ("d8h4", match.MATE)
    finally:
        engine.close()
    assert engine.process.poll() == 0


#Not every engine says how deep it looked, or how it likes its position
def test_plays_an_engine_that_reports_neither():
    engine = match.Engine(os.path.join(HERE, "SalmonPolicy.py"))
    try:
        move, score = engine.go([], 10)
        assert len(move) == 4 and score is None and engine.depth() == 0
    finally:
        engine.close()


#Otherwise the match would wait for its answer forever
def test_an_engine_that_dies_is_an_error():
    engine = match.Engine(os.path.join(HERE, "Salmon.py"))
    engine.process.kill()
    engine.process.wait()
    try:
        engine.go([], 10)
    except RuntimeError as e:
        assert "Salmon.py" in str(e)
    else:
        raise AssertionError("no error")
    finally:
        engine.close()


#Another version is that commit's files, whatever the working tree holds now
def test_exports_a_version_from_git():
    def git(*args, **kwargs):
        return subprocess.run(["git", *args], cwd=HERE, check=True, capture_output=True,
                              text=True, **kwargs).stdout

    tree = match.export("HEAD")
    listed = [line.split(maxsplit=3) for line in git("ls-tree", "-r", "HEAD").splitlines()]
    paths = "\n".join(os.path.join(tree, name) for _, _, _, name in listed)
    assert git("hash-object", "--stdin-paths", input=paths).split() == [sha for _, _, sha, _ in listed]


if __name__ == "__main__":
    failures = 0
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                test()
                print("ok", name)
            except Exception as e:
                failures += 1
                print("FAIL", name, repr(e))
    sys.exit(failures > 0)
