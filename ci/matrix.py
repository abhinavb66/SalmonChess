"""Which engines a diff touches, and the gauntlet job matrix (GITHUB_OUTPUT lines)."""
import json
import os
import sys
from fnmatch import fnmatch

#The same Stockfish levels for every engine but DeepSalmon: a rating shifts with the opponents
#(the Python Salmon rated ~2020 against 1800-2200 but ~2360 against these), so
#engines measured against different ones can't be compared.
ANCHORS = [2300, 2500, 2700]
#DeepSalmon wins nearly every game against those, which rates nothing. 3190 is the
#highest UCI_Elo there is.
DEEP_ANCHORS = [3100, 3190]
ENGINES = {
    "salmon": {"script": "Salmon.py", "anchors": ANCHORS},
    "nnue": {"script": "SalmonNNUE.py", "anchors": ANCHORS},
    "pure": {"script": "SalmonNNUEPure.py", "anchors": ANCHORS},
    "deep": {"script": "DeepSalmon.py", "anchors": DEEP_ANCHORS},
}
#Games per (engine, ref, anchor) job. Measured on the first run (2026-12-20,
#2 workers, 1 s/move): 60 games took 29-45 min on most runners but up to 71 min
#on slow ones, against a 75-min job timeout; 40 keeps the slowest near 50 min.
GAMES_PER_JOB = 40

_SHARED = ["gauntlet.py", "openings.txt", "requirements.txt", ".github/workflows/engine-ci.yml", "ci/*"]
_PATHS = {
    "salmon": ["Salmon.py", "minimax.py", "eval.py", "rust_minimax.py", "rust/*", "common.py",
               "book.py", "tablebase.py", "books/*"],
    "nnue": ["SalmonNNUE.py", "nnue/*", "rust/*", "nets/*", "common.py"],
    #borrows minimax's search helpers, eval's piece values and SalmonNNUE's net loading
    "pure": ["SalmonNNUEPure.py", "SalmonNNUE.py", "minimax.py", "eval.py",
             "nnue/alphabeta.py", "nnue/rust_alphabeta.py", "nnue/rust_engine.py",
             "nnue/network.py", "rust/*", "nets/*", "common.py"],
    #borrows eval's piece values
    "deep": ["DeepSalmon.py", "eval.py", "nnue/deep.py", "nnue/rust_deep.py", "nnue/valuenet.py",
             "nets/deep_*", "rust/*", "common.py"],
}
_EXCLUDE = {"nnue": ["nnue/training/*", "nnue/alphabeta.py", "nnue/rust_alphabeta.py",
                     "nnue/deep.py", "nnue/rust_deep.py", "nnue/valuenet.py", "nets/deep_*"],
            "pure": ["nets/deep_*"]}

def engines_touched(paths):
    out = []
    for eng in ENGINES:
        pats = _PATHS[eng] + _SHARED
        for p in paths:
            if any(fnmatch(p, x) for x in _EXCLUDE.get(eng, [])):
                continue
            if any(fnmatch(p, x) for x in pats):
                out.append(eng)
                break
    return out

#Engines whose script the diff adds: main has nothing to play or compare with
def new_engines(engines, added):
    return [e for e in engines if ENGINES[e]["script"] in added]

def gauntlet_matrix(engines, new=()):
    return [{"engine": e, "ref": ref, "anchor": a, "script": ENGINES[e]["script"]}
            for e in engines for ref in ("pr", "base") for a in ENGINES[e]["anchors"]
            if ref == "pr" or e not in new]

if __name__ == "__main__":
    eng = engines_touched([l.strip() for l in sys.stdin if l.strip()])
    print("engines=" + json.dumps(eng, separators=(",", ":")))
    new = new_engines(eng, os.environ.get("ADDED", "").splitlines())
    print("new=" + json.dumps(new, separators=(",", ":")))
    print("matrix=" + json.dumps(gauntlet_matrix(eng, new), separators=(",", ":")))
    print("games=%d" % GAMES_PER_JOB)
