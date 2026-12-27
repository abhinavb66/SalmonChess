#Speed benchmark + search signature as JSON, for the engine CI report.
#Run: python ci/bench.py --root <checkout> --engines salmon,nnue,pure [--reps 3] --out bench.json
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

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=".")
ap.add_argument("--engines", default="salmon,nnue,pure")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--out", required=True)
args = ap.parse_args()
engines = args.engines.split(",")
sys.path.insert(0, os.path.abspath(args.root))

import cozy_chess as cc

FENS = [None, "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 1"]
REPS = args.reps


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


#Fixed depth-5 alpha-beta: `search` is a module with bestMove and a nodes counter
def bench_alphabeta(search, **kw):
    rates, nodes = [], 0
    for _ in range(REPS):
        n = t = 0
        for b in boards():
            t0 = time.perf_counter()
            search.bestMove(b, depth=5, time=math.inf, **kw)
            t += time.perf_counter() - t0
            n += search.nodes
        rates.append(n / t)
        nodes = n  #deterministic, identical every rep
    return {"nps": statistics.median(rates), "nodes": nodes}


def bench_salmon():
    import minimax
    return bench_alphabeta(minimax)


def bench_pure():
    from nnue import alphabeta
    return bench_alphabeta(alphabeta, net=default_net())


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
            rust_engine.bestMove(b, time=math.inf, engine=engine, max_sims=20000)
            t += time.perf_counter() - t0
        rates.append(2 * 20000 / t)
    sig = str(rust_engine.bestMove(cc.Board(), time=math.inf, engine=engine, max_sims=2000))
    if hasattr(engine, "root_stats"):  #older trees: best move alone
        visits = sorted((u, v) for u, v, _ in engine.root_stats(cc.Board().fen(), [], 2000))
        sig += " " + hashlib.sha1(repr(visits).encode()).hexdigest()[:8]
    return {"sims_per_s": statistics.median(rates), "signature": sig}


out = {"cpu": cpu()}
if "salmon" in engines:
    out["salmon"] = bench_salmon()
if "nnue" in engines:
    out["nnue"] = bench_nnue()
if "pure" in engines:
    out["pure"] = bench_pure()
with open(args.out, "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
