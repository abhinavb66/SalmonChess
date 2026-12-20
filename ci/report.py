"""Render the engine CI PR comment and decide pass/fail."""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gauntlet  # noqa: E402
from ci import matrix  # noqa: E402

MARKER = "<!-- engine-ci-report -->"
_REFS = (("pr", "PR"), ("base", "main"))
_TITLE = {"salmon": "Salmon (1 s/move)", "nnue": "SalmonNNUE (Rust, 1 s/move)"}

def load_gauntlet(results_dir):
    out = {}
    for name in sorted(os.listdir(results_dir)):
        try:
            engine, ref, anchor = name[:-len(".jsonl")].rsplit("-", 2)
            anchor = int(anchor)
        except ValueError:
            continue  #stray file
        if not name.endswith(".jsonl"):
            continue
        scores = []
        with open(os.path.join(results_dir, name)) as f:
            for l in f:
                try:
                    scores.append(float(json.loads(l)["score"]))
                except (ValueError, KeyError, TypeError):
                    pass  #truncated or malformed line counts as unplayed
        out.setdefault((engine, ref), {})[anchor] = scores
    return out

def _elo(by_anchor):
    by_anchor = {a: s for a, s in by_anchor.items() if s}
    return gauntlet.rating(by_anchor) if by_anchor else None

def _fmt_elo(r):
    return "n/a" if r is None else "~%d±%d" % (round(r[0]), round(1.96 * r[1]))

def _pct(pr, base):
    return "n/a" if not pr or not base else "%+.0f%%" % ((pr / base - 1) * 100)

def _k(v):
    return "n/a" if v is None else "%.1fk" % (v / 1000)

def _same(pr, base):
    if pr is None or base is None:
        return "n/a"
    return "unchanged" if pr == base else "changed (main %s → PR %s)" % (base, pr)

def render(engines, gauntlet_data, bench, games_per_job, sha):
    if not engines:
        return "No engine changes — gauntlet and benchmark skipped.", True
    ok, played, planned = True, 0, 0
    lines = [MARKER, "## Engine CI report — %s" % sha[:7], ""]
    for eng in engines:
        data = {ref: gauntlet_data.get((eng, ref), {}) for ref, _ in _REFS}
        anchors = matrix.ENGINES[eng]["anchors"]
        for ref, _ in _REFS:
            for a in anchors:
                n = len(data[ref].get(a, []))
                played += n
                planned += games_per_job
                ok = ok and n >= games_per_job
        pr, base = _elo(data["pr"]), _elo(data["base"])
        if pr and base:
            d = pr[0] - base[0]
            ci = 1.96 * math.sqrt(pr[1] ** 2 + base[1] ** 2)
            diff = "%+d (95%% CI %+d..%+d)" % (round(d), round(d - ci), round(d + ci))
        else:
            diff = "n/a"
        b = {ref: bench.get(ref, {}).get(eng) or {} for ref, _ in _REFS}
        bkey, bname = ("nps", "nodes") if eng == "salmon" else ("sims_per_s", "signature")
        ok = ok and all(b[ref] for ref, _ in _REFS)
        lines += ["### " + _TITLE[eng], "",
                  "| | PR | main | diff |", "|---|---|---|---|",
                  "| Elo vs Stockfish | %s | %s | %s |" % (_fmt_elo(pr), _fmt_elo(base), diff),
                  "| Speed (%s) | %s | %s | %s |" % (
                      "nps" if eng == "salmon" else "sims/s", _k(b["pr"].get(bkey)),
                      _k(b["base"].get(bkey)), _pct(b["pr"].get(bkey), b["base"].get(bkey))),
                  ""]
        for ref, label in _REFS:
            lines.append("%s per anchor: %s  " % (label, " · ".join(
                "%d %d/%d" % (a, sum(data[ref].get(a, [])), len(data[ref].get(a, [])))
                for a in anchors)))
        what = "Fixed-depth-5 node count" if eng == "salmon" else "Fixed-sims signature"
        lines += ["", "%s: %s" % (what, _same(b["pr"].get(bname), b["base"].get(bname))), ""]
    cpu = bench.get("pr", {}).get("cpu") or bench.get("base", {}).get("cpu") or "unknown"
    lines.append("Games: %d/%d played. Runner: %s." % (played, planned, cpu))
    if not ok:
        lines.append("\n**Failed: games short of plan or benchmark data missing.**")
    return "\n".join(lines) + "\n", ok

def _load_json(path):
    try:
        with open(path) as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, TypeError, ValueError):
        return {}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--bench-pr")
    ap.add_argument("--bench-base")
    ap.add_argument("--sha", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    g = load_gauntlet(a.results) if os.path.isdir(a.results) else {}
    bench = {"pr": _load_json(a.bench_pr), "base": _load_json(a.bench_base)}
    md, ok = render(json.loads(a.engines), g, bench, matrix.GAMES_PER_JOB, a.sha)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(md)
    sys.exit(0 if ok else 1)
