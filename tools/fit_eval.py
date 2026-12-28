#Fit weights in eval.PAWN_TERMS, PIECE_TERMS or phaseVals to Salmon's own games. Needs the Rust
#extension, numpy and Stockfish ($STOCKFISH_PATH).
#  python3 tools/fit_eval.py openings openings.fen
#  python3 tools/fit_eval.py play openings.fen games.jsonl
#  python3 tools/fit_eval.py fit passed_pawns games.jsonl
#  python3 tools/fit_eval.py fit mobility,piece_counts games.jsonl     (piece_counts: add to phaseVals)
#The first two write 8000 balanced openings, then play one quick self-play game
#from each and keep up to 12 quiet positions, labelled with the game's result and
#a Stockfish score. play resumes where it stopped. fit solves a logistic
#regression for the named terms' weights with every other term as it stands,
#holding out every fifth game, and prints each weight's 95% range. Fit terms that
#overlap together: alone, one takes the blame for the other's error.

import json
import math
import os
import random
import sys
from multiprocessing import Pool

import chess
import chess.engine
import cozy_chess as cc
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common
import eval

STOCKFISH = os.environ.get("STOCKFISH_PATH", "/usr/games/stockfish")
WORKERS = 2
OPENINGS = 8000
PLIES = 8           #opening length
MARGIN = 90         #moves this close to Stockfish's best (cp) may open a game
DEPTH = 4           #self-play search depth
PER_GAME = 12
sf = rs = None


def start_worker():
    global sf, rs
    import salmon_nnue_rs
    rs = salmon_nnue_rs
    sf = chess.engine.SimpleEngine.popen_uci(STOCKFISH)


def white_cp(board, depth, **kw):
    info = sf.analyse(board, chess.engine.Limit(depth=depth), **kw)
    return info["score"].white().score(mate_score=3000)


def opening(i):
    rng = random.Random(1_000_003 + i)
    board = chess.Board()
    for _ in range(PLIES):
        infos = sf.analyse(board, chess.engine.Limit(depth=6), multipv=6)
        scores = [x["score"].relative.score(mate_score=10000) for x in infos]
        board.push(rng.choice([x["pv"][0] for x, s in zip(infos, scores)
                               if scores[0] - s <= MARGIN]))
    return None if board.is_game_over() or abs(white_cp(board, 8)) > 80 else board.fen()


def game(job):
    index, fen = job
    rng = random.Random(index)
    board = cc.Board.from_fen(fen)
    history, quiet, lead, result = [], [], 0, None
    while result is None:
        status, white = board.status(), board.side_to_move() == cc.Color.White
        if status == cc.GameStatus.Won:
            result = 0.0 if white else 1.0
        elif (status == cc.GameStatus.Drawn or common.insufficient_material(board)
              or history.count(board.hash()) >= 2 or len(history) >= 300):
            result = 0.5
        else:
            f = board.fen()
            move, score, _, _ = rs.search_classic(f, history, DEPTH, math.inf)
            score = score if white else -score
            sign = 0 if abs(score) < 800 else (1 if score > 0 else -1)
            lead = lead + sign if sign and lead * sign >= 0 else sign
            if abs(lead) >= 6:
                result = 1.0 if lead > 0 else 0.0
                break
            #quiet: no capture changes the score, so the static eval can be fitted
            if len(history) >= 4 and not board.checkers() and abs(score) < 2000:
                static = rs.classic_eval(f, []) * (1 if white else -1)
                if rs.classic_value(f, [], 0, True, False)[0] == static:
                    quiet.append(f)
            history.append(board.hash())
            board.play(common.from_uci(board, move))
    rows = [(f, white_cp(chess.Board(f), 8, game=object()))
            for f in rng.sample(quiet, min(PER_GAME, len(quiet)))]
    return {"game": index, "result": result, "positions": rows}


def make_openings(out):
    found, i = {}, 0
    with Pool(WORKERS, start_worker) as pool:
        while len(found) < OPENINGS:
            for fen in pool.map(opening, range(i, i + 500), chunksize=10):
                if fen:
                    found.setdefault(" ".join(fen.split()[:4]), fen)
            i += 500
    with open(out, "w") as f:
        f.write("\n".join(list(found.values())[:OPENINGS]) + "\n")


def play(openings_path, out):
    with open(openings_path) as f:
        openings = f.read().split("\n")[:-1]
    done = set()
    if os.path.exists(out):
        with open(out) as f:
            done = {json.loads(line)["game"] for line in f}
    todo = [(i, fen) for i, fen in enumerate(openings) if i not in done]
    with Pool(WORKERS, start_worker) as pool, open(out, "a") as f:
        for row in pool.imap_unordered(game, todo):
            f.write(json.dumps(row) + "\n")
            f.flush()


#Knights, bishops, rooks and queens, White's minus Black's.
def piece_counts(board):
    return [len(board.colored_pieces(cc.Color.White, piece)) - len(board.colored_pieces(cc.Color.Black, piece))
            for piece in eval._NONPAWN]


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit(names, paths, ridge=20.0):
    eval.PIECE_TERMS.append((piece_counts, (0,) * 4, (0,) * 4))
    known = {term[0].__name__: (group, i) for group in (eval.PAWN_TERMS, eval.PIECE_TERMS)
             for i, term in enumerate(group)}
    terms, labels = [], []
    for name in names.split(","):
        group, i = known[name]
        features, mid, _ = group[i]
        group[i] = (features, (0,) * len(mid), (0,) * len(mid))
        terms.append(features)
        labels += [f"{name}[{i}]" for i in range(len(mid))]
    n = len(labels)
    X, base, result, engine, held = [], [], [], [], []
    for path in paths:
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                for fen, cp in row["positions"]:
                    board = cc.Board.from_fen(fen)
                    counts = [x for features in terms for x in features(board)]
                    X.append([0] * n + counts if eval.endGame(board) else counts + [0] * n)
                    base.append(eval.eval_board(board))
                    result.append(row["result"])
                    engine.append(1 / (1 + 10 ** (-cp / 400)))
                    held.append(row["game"] % 5 == 0)
    X, base, held = np.array(X, float), np.array(base, float), np.array(held)
    target = (np.array(result) + np.array(engine)) / 2
    train = ~held

    #the scale that turns centipawns into expected score, on the eval as it is
    k = math.log(10) / 400
    for _ in range(50):
        p = sigmoid(k * base[train])
        k -= np.sum((p - target[train]) * base[train]) / np.sum(p * (1 - p) * base[train] ** 2)

    #Newton's method on the cross-entropy, with a little ridge
    weights, A, offset = np.zeros(2 * n), k * X[train], k * base[train]
    R = ridge * k * k * np.eye(2 * n)
    for _ in range(40):
        p = sigmoid(offset + A @ weights)
        H = (A * (p * (1 - p))[:, None]).T @ A + R
        step = np.linalg.solve(H, A.T @ (p - target[train]) + R @ weights)
        weights -= step
        if np.abs(step).max() < 1e-6:
            break
    margin = 1.96 * np.sqrt(np.diag(np.linalg.inv(H)))
    weights = np.rint(weights)

    def loss(w, mask):
        p, t = sigmoid(k * (base[mask] + X[mask] @ w)), target[mask]
        return float(-np.mean(t * np.log(p + 1e-12) + (1 - t) * np.log(1 - p + 1e-12)))

    print(f"{len(target)} positions, {held.sum()} held out, k = 1/{1 / k:.0f} cp")
    print(f"held-out loss {loss(np.zeros(2 * n), held):.5f} -> {loss(weights, held):.5f}")
    print(f"{'':20} {'middlegame':>12} {'endgame':>12}")
    for i, label in enumerate(labels):
        print(f"{label:20}" + "".join(f" {weights[j]:+5.0f} ± {margin[j]:4.0f}" for j in (i, n + i)))


if __name__ == "__main__":
    command, args = sys.argv[1], sys.argv[2:]
    if command == "openings":
        make_openings(args[0])
    elif command == "play":
        play(args[0], args[1])
    elif command == "fit":
        fit(args[0], args[1:])
    else:
        sys.exit("usage: fit_eval.py openings|play|fit ...")
