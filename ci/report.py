"""Render the engine CI PR comment and decide pass/fail."""
import argparse
import glob
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gauntlet  # noqa: E402
from ci import matrix  # noqa: E402

MARKER = "<!-- engine-ci-report -->"
_REFS = (("pr", "PR"), ("base", "main"))
#"1 s/move" mirrors GAUNTLET_SALMON_TIME in .github/workflows/engine-ci.yml
_TITLE = {"salmon": "Salmon (1 s/move)", "nnue": "SalmonNNUE (Rust, 1 s/move)",
          "pure": "SalmonNNUEPure (1 s/move)", "deep": "DeepSalmon (1 s/move)"}
#(speed key, speed unit, signature key, signature label) of each engine's bench.py data
_AB_BENCH = ("nps", "nps", "nodes", "Fixed-depth-5 node count")
_BENCH = {"salmon": _AB_BENCH, "pure": _AB_BENCH,
          "deep": ("nps", "nps", "nodes", "Fixed-depth-12 node count"),
          "nnue": ("sims_per_s", "sims/s", "signature", "Fixed-sims signature")}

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

#(median, min, max) of one ref's bench reps, or None
def _spread(reps, key):
    v = [r[key] for r in reps if r.get(key)]
    return (statistics.median(v), min(v), max(v)) if v else None

def _fmt_speed(s):
    return "n/a" if s is None else "%s (%.1f–%.1fk)" % (_k(s[0]), s[1] / 1000, s[2] / 1000)

def _speed_diff(pr, base):
    if pr is None or base is None:
        return "n/a"
    noise = abs(pr[0] - base[0]) < max(pr[2] - pr[1], base[2] - base[1])
    return _pct(pr[0], base[0]) + (" (within noise)" if noise else "")

def _same(pr, base):
    if pr is None or base is None:
        return "n/a"
    return "unchanged" if pr == base else "changed (main %s → PR %s)" % (base, pr)

#`new` engines are not on main, so only the PR's games are planned
def render(engines, gauntlet_data, bench, games_per_job, sha, new=()):
    if not engines:
        return MARKER + "\nNo engine changes — gauntlet and benchmark skipped.\n", True
    ok, played, planned = True, 0, 0
    lines = [MARKER, "## Engine CI report — %s" % sha[:7], ""]
    for eng in engines:
        data = {ref: gauntlet_data.get((eng, ref), {}) for ref, _ in _REFS}
        anchors = matrix.ENGINES[eng]["anchors"]
        for ref, _ in _REFS:
            if ref == "base" and eng in new:
                continue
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
        reps = {ref: [r[eng] for r in bench.get(ref, []) if r.get(eng)] for ref, _ in _REFS}
        bkey, unit, bname, what = _BENCH[eng]
        #main missing means bench.py can't drive main's engine API (workflow writes {}): not a failure
        ok = ok and bool(reps["pr"])
        sp = {ref: _spread(reps[ref], bkey) for ref, _ in _REFS}
        det = {ref: reps[ref][0].get(bname) if reps[ref] else None for ref, _ in _REFS}  #same every rep
        why = "new engine" if eng in new else "bench incompatible"
        base_speed = _fmt_speed(sp["base"]) if reps["base"] else "n/a (%s)" % why
        lines += ["### " + _TITLE[eng], "",
                  "| | PR | main | diff |", "|---|---|---|---|",
                  "| Elo vs Stockfish | %s | %s | %s |" % (_fmt_elo(pr), _fmt_elo(base), diff),
                  "| Speed (%s, median (min–max)) | %s | %s | %s |" % (
                      unit, _fmt_speed(sp["pr"]),
                      base_speed, _speed_diff(sp["pr"], sp["base"])),
                  ""]
        for ref, label in _REFS[:1] if eng in new else _REFS:
            lines.append("%s per anchor: %s  " % (label, " · ".join(
                "%d %g/%d" % (a, sum(data[ref].get(a, [])), len(data[ref].get(a, [])))
                for a in anchors)))
        lines += ["", "%s: %s" % (what, _same(det["pr"], det["base"])), ""]
    cpu = next((r["cpu"] for ref, _ in _REFS for r in bench.get(ref, []) if r.get("cpu")), "unknown")
    lines.append("Games: %d/%d played. Runner: %s." % (played, planned, cpu))
    if not ok:
        lines.append("\n**Failed: games short of plan or PR benchmark data missing.**")
    return "\n".join(lines) + "\n", ok

#{"pr": [rep, ...], "base": [...]} from bench-<ref>-<rep>[-<engine>].json files
def load_bench(bench_dir):
    out = {ref: [] for ref, _ in _REFS}
    for path in sorted(glob.glob(os.path.join(bench_dir, "bench-*-*.json"))):
        ref = os.path.basename(path).split("-")[1]
        if ref in out:
            out[ref].append(_load_json(path))
    return out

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
    ap.add_argument("--new", default="[]")
    ap.add_argument("--results", required=True)
    ap.add_argument("--bench-dir", default=".")
    ap.add_argument("--sha", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    g = load_gauntlet(a.results) if os.path.isdir(a.results) else {}
    bench = load_bench(a.bench_dir)
    md, ok = render(json.loads(a.engines), g, bench, matrix.GAMES_PER_JOB, a.sha,
                    json.loads(a.new))
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(md)
    sys.exit(0 if ok else 1)
