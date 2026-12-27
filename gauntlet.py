#Gauntlet harness: estimate SalmonChess's playing strength by playing it against
#Stockfish pinned to fixed UCI_Elo anchors over UCI, then computing a performance
#rating.
#
#Games run in parallel across worker processes (default: one per CPU core). Each
#game result is appended (under a lock) to a single JSONL file, so the run is
#resumable across restarts: rerun `python3 gauntlet.py` and it continues with
#only the not-yet-played games. Run `python3 gauntlet.py report` at any time to
#summarize results so far. Each game's moves are saved as its own PGN in
#<results name>-pgn/ beside the JSONL, which records the filename.
#
#Salmon uses a FIXED DEPTH by default so its strength is independent of CPU
#contention when many workers saturate the cores (a time budget would search
#fewer nodes under load and bias the estimate low). Set GAUNTLET_SALMON_TIME to
#use a time control instead.
#
#Games start from the openings in openings.txt, each played once with either
#colour (games 2k and 2k+1 share opening k). Past twice the list's length the
#openings repeat.
#
#Config via env vars:
#  GAUNTLET_ANCHORS="1320,1500,1700,1900"  GAUNTLET_GAMES=25
#  GAUNTLET_WORKERS=<cpu count>            GAUNTLET_MAX_PLIES=200
#  GAUNTLET_SALMON_DEPTH=6                 GAUNTLET_SALMON_TIME=<seconds, overrides depth>
#  GAUNTLET_SF_TIME=0.3                    GAUNTLET_RESULTS=<results jsonl path>

import datetime
import itertools
import json
import math
import os
import sys
import multiprocessing as mp

import chess
import chess.engine
import chess.pgn

HERE = os.path.dirname(os.path.abspath(__file__))
#Engine under test; GAUNTLET_ENGINE selects the entry script (e.g. SalmonNNUE.py).
ENGINE_SCRIPT = os.environ.get("GAUNTLET_ENGINE", "Salmon.py")
SALMON = [sys.executable, os.path.join(HERE, ENGINE_SCRIPT)]
STOCKFISH = os.environ.get("STOCKFISH_PATH", "/usr/games/stockfish")
#Keep the historical filename for the default engine; suffix others by stem.
_STEM = os.path.splitext(os.path.basename(ENGINE_SCRIPT))[0]
RESULTS = os.environ.get("GAUNTLET_RESULTS") or os.path.join(
    HERE, "gauntlet_results.jsonl" if ENGINE_SCRIPT == "Salmon.py"
    else f"gauntlet_results_{_STEM}.jsonl")
H2H_RESULTS = os.path.join(HERE, "h2h_results.jsonl")
OPENINGS_FILE = os.path.join(HERE, "openings.txt")

ANCHORS = [int(x) for x in os.environ.get("GAUNTLET_ANCHORS", "1320,1500,1700,1900").split(",")]
GAMES_PER_ANCHOR = int(os.environ.get("GAUNTLET_GAMES", "25"))
WORKERS = int(os.environ.get("GAUNTLET_WORKERS", str(os.cpu_count() or 1)))
MAX_PLIES = int(os.environ.get("GAUNTLET_MAX_PLIES", "200"))
SF_TIME = float(os.environ.get("GAUNTLET_SF_TIME", "0.3"))
SALMON_DEPTH = int(os.environ.get("GAUNTLET_SALMON_DEPTH", "6"))
SALMON_TIME = os.environ.get("GAUNTLET_SALMON_TIME")        #if set, overrides depth

_MATERIAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
             chess.ROOK: 5, chess.QUEEN: 9}


def _salmon_limit():
    if SALMON_TIME is not None:
        return chess.engine.Limit(time=float(SALMON_TIME))
    return chess.engine.Limit(depth=SALMON_DEPTH)


#Adjudicate a game that hit the ply cap by material balance (>= 4 pawns wins).
def _adjudicate(board):
    bal = 0
    for piece in board.piece_map().values():
        v = _MATERIAL.get(piece.piece_type, 0)
        bal += v if piece.color == chess.WHITE else -v
    if bal >= 4:
        return chess.WHITE
    if bal <= -4:
        return chess.BLACK
    return None


#[(name, [moves])] from "name: SAN moves" lines
def load_openings(path):
    openings = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, sans = line.split(":")
            board = chess.Board()
            openings.append((name, [board.push_san(san) for san in sans.split()]))
    return openings


#Games 2k and 2k+1 are opening k with the colours swapped
def opening_for(openings, gidx):
    return openings[gidx // 2 % len(openings)]


def _warn_if_openings_repeat(games, openings):
    if games > 2 * len(openings):
        print(f"note: openings repeat after {2 * len(openings)} games "
              f"({len(openings)} openings), so later games can duplicate earlier ones")


def pgn_dir(results):
    return os.path.splitext(results)[0] + "-pgn"


def _name(script):
    return os.path.splitext(os.path.basename(script))[0]


def _limit_str(limit):
    return f"depth {limit.depth}" if limit.time is None else f"{limit.time:g}s/move"


#A finished game as PGN. `first` and `second` are (name, limit, elo or None) of
#play_game's two engines.
def game_pgn(board, score, first_white, term, first, second, event, round_,
             opening):
    game = chess.pgn.Game.from_board(board)
    name, moves = opening
    if moves:
        node = game
        for _ in moves:
            node = node.next()
        node.comment = "end of opening"
    white, black = (first, second) if first_white else (second, first)
    white_score = score if first_white else 1.0 - score
    h = game.headers
    h["Event"] = event
    h["Date"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y.%m.%d")
    h["Round"] = str(round_)
    h["Opening"] = name
    #from the score: board.result() is "*" for an adjudicated game
    h["Result"] = {1.0: "1-0", 0.5: "1/2-1/2", 0.0: "0-1"}[white_score]
    for colour, (player, limit, elo) in (("White", white), ("Black", black)):
        h[colour] = player
        h[colour + "TimeControl"] = _limit_str(limit)  #PGN has no per-move TimeControl
        if elo is not None:
            h[colour + "Elo"] = str(elo)
    if term == "rules":
        h["Termination"] = "normal"
        h["Reason"] = board.outcome(claim_draw=True).termination.name.lower().replace("_", " ")
    else:
        h["Termination"] = "adjudication"
        h["Reason"] = (f"material at the {MAX_PLIES}-ply cap" if board.ply() >= MAX_PLIES
                       else "material, after an engine returned no move")
    return game


#Write one game to its own file and return the filename. Exclusive creation
#never overwrites: a resumed run can replay a game index, and workers race.
def save_pgn(game, directory, stem):
    os.makedirs(directory, exist_ok=True)
    for i in itertools.count(1):
        name = f"{stem}.pgn" if i == 1 else f"{stem}-{i}.pgn"
        try:
            with open(os.path.join(directory, name), "x", encoding="utf-8") as f:
                print(game, file=f, end="\n\n")
            return name
        except FileExistsError:
            pass


#Play one game; return (salmon_score in {0,0.5,1}, plies, termination_str, board).
def play_game(salmon, stockfish, salmon_white, salmon_limit, sf_limit, opening=()):
    board = chess.Board()
    #pushed, not set from a FEN, so the engines get the moves as history
    for move in opening:
        board.push(move)
    while not board.is_game_over(claim_draw=True) and board.ply() < MAX_PLIES:
        engine = salmon if (board.turn == chess.WHITE) == salmon_white else stockfish
        limit = salmon_limit if engine is salmon else sf_limit
        result = engine.play(board, limit)
        if result.move is None:
            break
        board.push(result.move)

    if board.is_game_over(claim_draw=True):
        winner = board.outcome(claim_draw=True).winner
        term = "rules"
    else:
        winner = _adjudicate(board)
        term = "adjudicated"

    if winner is None:
        score = 0.5
    else:
        score = 1.0 if (winner == chess.WHITE) == salmon_white else 0.0
    return score, board.ply(), term, board


#Worker process: drain tasks from the queue, append each result under the lock.
def _worker(task_q, lock):
    openings = load_openings(OPENINGS_FILE)
    salmon_limit = _salmon_limit()
    sf_limit = chess.engine.Limit(time=SF_TIME)
    salmon = chess.engine.SimpleEngine.popen_uci(SALMON)
    stockfish = None
    try:
        #inside the try: an engine left running keeps a crashed worker alive
        stockfish = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
        #a blocking get up to an end marker: get_nowait raises Empty on a
        #non-empty queue while another worker is reading it
        for anchor, gidx in iter(task_q.get, None):
            stockfish.configure({"UCI_LimitStrength": True, "UCI_Elo": anchor})
            salmon_white = (gidx % 2 == 0)
            opening = opening_for(openings, gidx)
            score, plies, term, board = play_game(salmon, stockfish, salmon_white,
                                                  salmon_limit, sf_limit, opening[1])
            game = game_pgn(board, score, salmon_white, term,
                            (_name(ENGINE_SCRIPT), salmon_limit, None),
                            ("Stockfish", sf_limit, anchor), "SalmonChess gauntlet", gidx + 1,
                            opening)
            pgn = save_pgn(game, pgn_dir(RESULTS), f"{anchor}-g{gidx + 1:03d}")
            line = json.dumps({"anchor": anchor, "game": gidx, "salmon_white": salmon_white,
                               "score": score, "plies": plies, "term": term, "pgn": pgn,
                               "opening": opening[0]})
            with lock:
                with open(RESULTS, "a") as f:
                    f.write(line + "\n")
            print(f"  vs {anchor}  game {gidx + 1}/{GAMES_PER_ANCHOR}  "
                  f"salmon={'W' if salmon_white else 'B'}  score={score}  "
                  f"{plies}p {term}", flush=True)
    finally:
        salmon.quit()
        if stockfish:
            stockfish.quit()


def _records():
    if not os.path.exists(RESULTS):
        return []
    with open(RESULTS) as f:
        return [json.loads(line) for line in f if line.strip()]


#{anchor: indices of its finished games}. Workers finish out of order, so a count
#doesn't say which games are done. Records from before "game" was saved each take
#the lowest free index of their colour (even is white), which keeps the balance.
def done_games(records):
    done = {}
    for r in records:
        if "game" in r:
            done.setdefault(r["anchor"], set()).add(r["game"])
    for r in records:
        if "game" not in r:
            taken = done.setdefault(r["anchor"], set())
            i = 0 if r.get("salmon_white", True) else 1
            while i in taken:
                i += 2
            taken.add(i)
    return done


#The (anchor, game index) pairs still to play.
def pending(done, anchors, games):
    return [(a, g) for a in anchors for g in range(games) if g not in done.get(a, ())]


def run():
    control = f"time {SALMON_TIME}s/move" if SALMON_TIME is not None else f"depth {SALMON_DEPTH}"
    done = done_games(_records())
    tasks = pending(done, ANCHORS, GAMES_PER_ANCHOR)

    n_workers = max(1, min(WORKERS, len(tasks)))
    print(f"Salmon ({control}) vs Stockfish @ UCI_Elo {ANCHORS}, "
          f"{GAMES_PER_ANCHOR} games/anchor (SF {SF_TIME}s/move, cap {MAX_PLIES} plies)")
    print(f"{len(tasks)} games to play across {n_workers} workers "
          f"({sum(map(len, done.values()))} already done)")
    _warn_if_openings_repeat(GAMES_PER_ANCHOR, load_openings(OPENINGS_FILE))
    if not tasks:
        report()
        return

    task_q = mp.Queue()
    for t in tasks + [None] * n_workers:  #one end marker each
        task_q.put(t)
    #if every worker crashes, don't wait at exit to flush what nobody will read
    task_q.cancel_join_thread()
    lock = mp.Lock()
    procs = [mp.Process(target=_worker, args=(task_q, lock)) for _ in range(n_workers)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    report()
    #A crashed worker or missing games must fail the run (CI relies on this).
    bad = [p.exitcode for p in procs if p.exitcode != 0]
    done = done_games(_records())
    planned = set(range(GAMES_PER_ANCHOR))
    short = shortfall({a: len(g & planned) for a, g in done.items()},
                      ANCHORS, GAMES_PER_ANCHOR)
    if bad or short > 0:
        print(f"gauntlet failed: worker exit codes {bad}, {short} games short of plan",
              file=sys.stderr)
        sys.exit(1)


#Performance rating from a score rate p against opponents rated R:
#  perf = R + 400 * log10(p / (1 - p)), clamped for sweeps of 0% / 100%.
def _perf(p, r):
    p = min(max(p, 0.01), 0.99)
    return r + 400 * math.log10(p / (1 - p))


#Games planned but not played.
def shortfall(done, anchors, games):
    return sum(max(0, games - done.get(a, 0)) for a in anchors)


#Overall (elo, se): mean of per-anchor performance and its standard error.
def rating(by_anchor):
    perfs, var = [], 0.0
    for anchor, scores in by_anchor.items():
        n = len(scores)
        p = min(max(sum(scores) / n, 0.01), 0.99)
        perfs.append(_perf(p, anchor))
        var += (400 / math.log(10) / math.sqrt(n * p * (1 - p))) ** 2
    return sum(perfs) / len(perfs), math.sqrt(var) / len(perfs)


def report():
    if not os.path.exists(RESULTS):
        print("No results yet.")
        return
    by_anchor = {}
    for line in open(RESULTS):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        by_anchor.setdefault(rec["anchor"], []).append(rec["score"])

    print("\n=== Gauntlet results ===")
    total_games = 0
    for anchor in sorted(by_anchor):
        scores = by_anchor[anchor]
        n = len(scores)
        total_games += n
        s = sum(scores)
        p = s / n
        perf = _perf(p, anchor)
        se = math.sqrt(max(p * (1 - p), 1e-9) / n)
        lo, hi = _perf(p - 1.96 * se, anchor), _perf(p + 1.96 * se, anchor)
        print(f"vs Stockfish {anchor}:  {s:.1f}/{n}  ({100 * p:.0f}%)  "
              f"-> perf ~{perf:.0f} Elo  (95% CI {lo:.0f}..{hi:.0f})")

    if by_anchor:
        print(f"\nOverall estimate (mean of per-anchor performance, {total_games} games): "
              f"~{rating(by_anchor)[0]:.0f} Elo")
        print("Caveat: Stockfish UCI_Elo anchors are approximate and time-control "
              "dependent; treat this as a ballpark.")


#Head-to-head: Salmon vs SalmonNNUE (scripts overridable via H2H_A / H2H_B),
#alternating colors, reusing play_game with two engine subprocesses.
def h2h(games=20):
    script_a = os.environ.get("H2H_A", "Salmon.py")
    script_b = os.environ.get("H2H_B", "SalmonNNUE.py")
    eng_a = chess.engine.SimpleEngine.popen_uci([sys.executable, os.path.join(HERE, script_a)])
    eng_b = chess.engine.SimpleEngine.popen_uci([sys.executable, os.path.join(HERE, script_b)])
    limit = _salmon_limit()
    openings = load_openings(OPENINGS_FILE)
    _warn_if_openings_repeat(games, openings)
    print(f"h2h: {script_a} vs {script_b}, {games} games "
          f"({'time ' + SALMON_TIME + 's' if SALMON_TIME else 'depth ' + str(SALMON_DEPTH)}/move)")
    a_score = 0.0
    try:
        for g in range(games):
            a_white = (g % 2 == 0)
            opening = opening_for(openings, g)
            #play_game scores its first engine; pass A as "salmon".
            score, plies, term, board = play_game(eng_a, eng_b, a_white, limit, limit,
                                                  opening[1])
            a_score += score
            game = game_pgn(board, score, a_white, term, (_name(script_a), limit, None),
                            (_name(script_b), limit, None), "SalmonChess h2h", g + 1,
                            opening)
            pgn = save_pgn(game, pgn_dir(H2H_RESULTS), f"g{g + 1:03d}")
            with open(H2H_RESULTS, "a") as f:
                f.write(json.dumps({"a": script_a, "b": script_b, "a_white": a_white,
                                    "a_score": score, "plies": plies, "term": term,
                                    "pgn": pgn, "opening": opening[0]}) + "\n")
            print(f"  game {g + 1}/{games}  {script_a}={'W' if a_white else 'B'}  "
                  f"score={score}  {plies}p {term}", flush=True)
    finally:
        eng_a.quit()
        eng_b.quit()
    p = a_score / games
    diff = _perf(p, 0)
    print(f"\n{script_a} vs {script_b}: {a_score:.1f}/{games} ({100 * p:.0f}%)"
          f"  -> Elo diff ~{diff:+.0f} for {script_a}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "report":
        report()
    elif len(sys.argv) > 1 and sys.argv[1] == "h2h":
        h2h(int(sys.argv[2]) if len(sys.argv) > 2 else 20)
    else:
        run()
