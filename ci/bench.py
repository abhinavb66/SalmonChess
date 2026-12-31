#Speed benchmark + search signature as JSON, for the engine CI report.
#Run: python ci/bench.py --root <checkout> --engines salmon,nnue,pure,deep [--reps 3] --out bench.json
#Imports engine modules from --root only (not bench_speed/bench_mcts: they run
#at import time and the base checkout's copies may differ).

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time

import cozy_chess as cc

#Opening, tactical and quiet middlegames, endgames: a change that only matters
#in one phase must still move the numbers
FENS = [
    None,
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 1 5",  #Italian
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",  #tactics (Kiwipete)
    "r2q1rk1/pp2bppp/2n1bn2/3p4/3N4/2N1B1P1/PP2PPBP/R2Q1RK1 w - - 5 11",  #quiet
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",  #rook endgame
    "8/5pk1/4p1p1/3n3p/7P/4BPP1/5K2/8 b - - 0 40",  #bishop vs knight
]
DEPTH = 5           #of the alpha-beta searches
DEEP_DEPTH = 12     #of DeepSalmon's, which spends far fewer nodes on a depth
NNUE_SIMS = 8000    #per position, timed
REPS = 3


def boards():
    return [cc.Board() if f is None else cc.Board.from_fen(f) for f in FENS]


def cpu():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


#Fixed-depth alpha-beta: `search` is a module with bestMove and a nodes counter
def bench_alphabeta(search, depth=None, **kw):
    rates, nodes = [], 0
    for _ in range(REPS):
        n = t = 0
        for b in boards():
            t0 = time.perf_counter()
            search.bestMove(b, depth=depth or DEPTH, time=math.inf, **kw)
            t += time.perf_counter() - t0
            n += search.nodes
        rates.append(n / t)
        nodes = n  #deterministic, identical every rep
    return {"nps": statistics.median(rates), "nodes": nodes}


def bench_salmon():
    import rust_minimax
    if not rust_minimax.AVAILABLE:
        sys.exit("salmon_nnue_rs has no search_classic; refusing to benchmark the Python fallback")
    return bench_alphabeta(rust_minimax)


def bench_pure():
    from nnue import rust_alphabeta, rust_engine
    if not rust_alphabeta.AVAILABLE:
        sys.exit("salmon_nnue_rs has no search_ab; refusing to benchmark the Python fallback")
    engine = rust_engine.make_engine(default_net(), tree_reuse=False)
    return bench_alphabeta(rust_alphabeta, engine=engine)


#Starts every position afresh: DeepSalmon remembers earlier searches
class _Forgetful:
    def __init__(self, search, engine):
        self.search, self.engine = search, engine

    def bestMove(self, board, depth, time):
        self.engine.clear()
        self.search.bestMove(board, depth=depth, time=time, engine=self.engine)
        self.nodes = self.search.nodes


def bench_deep():
    from nnue import rust_deep
    if not rust_deep.AVAILABLE:
        sys.exit("salmon_nnue_rs has no DeepEngine; refusing to benchmark the Python fallback")
    import DeepSalmon
    from nnue import valuenet
    path = DeepSalmon._DEFAULT_NET
    net = valuenet.ValueNet.load(path) if os.path.exists(path) else valuenet.make_random_net()
    return bench_alphabeta(_Forgetful(rust_deep, rust_deep.make_engine(net)), DEEP_DEPTH)


def default_net():
    import SalmonNNUE
    from nnue import network
    path = SalmonNNUE._DEFAULT_NET
    return network.Net.load(path) if os.path.exists(path) else network.make_random_net(0)


def bench_nnue():
    from nnue import rust_engine
    if not rust_engine.AVAILABLE:
        sys.exit("salmon_nnue_rs not available; refusing to benchmark the Python fallback")
    engine = rust_engine.make_engine(default_net(), tree_reuse=False)
    rates = []
    for _ in range(REPS):
        t = 0
        for b in boards():
            t0 = time.perf_counter()
            rust_engine.bestMove(b, time=math.inf, engine=engine, max_sims=NNUE_SIMS)
            t += time.perf_counter() - t0
        rates.append(len(FENS) * NNUE_SIMS / t)
    return {"sims_per_s": statistics.median(rates),
            "signature": nnue_signature(rust_engine, engine)}


#The start position's best move, and a hash of every position's search
def nnue_signature(rust_engine, engine):
    results = []
    for b in boards():
        results.append(str(rust_engine.bestMove(b, time=math.inf, engine=engine, max_sims=2000)))
        if hasattr(engine, "root_stats"):  #older trees: best move alone
            results.append(sorted((u, v) for u, v, _ in engine.root_stats(b.fen(), [], 2000)))
    return "%s %s" % (results[0], hashlib.sha1(repr(results).encode()).hexdigest()[:8])


def main():
    global REPS
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--engines", default="salmon,nnue,pure,deep")
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    engines = args.engines.split(",")
    REPS = args.reps
    sys.path.insert(0, os.path.abspath(args.root))

    out = {"cpu": cpu()}
    if "salmon" in engines:
        out["salmon"] = bench_salmon()
    if "nnue" in engines:
        out["nnue"] = bench_nnue()
    if "pure" in engines:
        out["pure"] = bench_pure()
    if "deep" in engines:
        out["deep"] = bench_deep()
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
