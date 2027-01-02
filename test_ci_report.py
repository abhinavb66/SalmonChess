import json
import os
import subprocess
import sys
import tempfile

from ci import matrix, report

ANCHORS = matrix.ENGINES["salmon"]["anchors"]

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ci", "report.py")

def _scores(n, wins):  #n games, `wins` of them won, rest lost
    return [1.0] * wins + [0.0] * (n - wins)

def test_render_full_report():
    g = {("salmon", "pr"): {a: _scores(4, 2) for a in ANCHORS},
         ("salmon", "base"): {a: _scores(4, 2) for a in ANCHORS}}
    bench = {"pr": [{"salmon": {"nps": v, "nodes": 123}, "cpu": "X"} for v in (40800.0, 40700.0, 40900.0)],
             "base": [{"salmon": {"nps": v, "nodes": 123}, "cpu": "X"} for v in (40000.0, 39900.0, 40100.0)]}
    md, ok = report.render(["salmon"], g, bench, 4, "abc1234")
    assert ok
    assert md.startswith("<!-- engine-ci-report -->")
    assert "### Salmon" in md and "SalmonNNUE" not in md
    assert "unchanged" in md and "+2%" in md and "within noise" not in md
    assert "40.8k (40.7–40.9k)" in md and "40.0k (39.9–40.1k)" in md  #median (min–max)
    assert "Games: 24/24" in md and "Runner: X" in md

def test_speed_within_noise():
    g = {("salmon", ref): {a: _scores(4, 2) for a in ANCHORS} for ref in ("pr", "base")}
    bench = {"pr": [{"salmon": {"nps": v, "nodes": 1}} for v in (52000.0, 60000.0, 73000.0)],
             "base": [{"salmon": {"nps": v, "nodes": 1}} for v in (55000.0, 56000.0, 57000.0)]}
    md, ok = report.render(["salmon"], g, bench, 4, "abc1234")
    assert ok and "+7% (within noise)" in md  #|60k-56k| < PR spread 21k

def test_base_bench_missing_passes():
    g = {("salmon", ref): {a: _scores(4, 2) for a in ANCHORS} for ref in ("pr", "base")}
    bench = {"pr": [{"salmon": {"nps": 1000.0, "nodes": 1}}], "base": [{}, {}]}
    md, ok = report.render(["salmon"], g, bench, 4, "abc1234")
    assert ok and "n/a (bench incompatible)" in md and "Failed" not in md

def test_short_games_fail():
    g = {("salmon", "pr"): {a: _scores(3, 1) if a == ANCHORS[0] else _scores(4, 2) for a in ANCHORS},
         ("salmon", "base"): {a: _scores(4, 2) for a in ANCHORS}}
    bench = {"pr": [{"salmon": {"nps": 1.0, "nodes": 1}}], "base": [{"salmon": {"nps": 1.0, "nodes": 2}}]}
    md, ok = report.render(["salmon"], g, bench, 4, "abc1234")
    assert not ok
    assert "Games: 23/24" in md
    assert "changed (main 2 → PR 1)" in md

def test_no_engines_passes():
    md, ok = report.render([], {}, {"pr": [], "base": []}, 4, "abc1234")
    assert ok and "No engine changes" in md
    assert md.startswith(report.MARKER)  #or the next run would not find the comment

def test_missing_ref_renders_and_fails():
    g = {("salmon", "pr"): {a: _scores(4, 2) for a in ANCHORS}}
    md, ok = report.render(["salmon"], g, {"pr": [], "base": []}, 4, "abc1234")
    assert not ok and "n/a" in md and "Games: 12/24" in md

def test_load_bench_groups_reps_by_ref():
    with tempfile.TemporaryDirectory() as d:
        for name, body in (("bench-pr-1.json", '{"cpu": "X"}'), ("bench-pr-2.json", '{"cpu": "Y"}'),
                           ("bench-base-1.json", "{}"), ("bench-base-2.json", "not json"),
                           ("bench-other-1.json", "{}"), ("notes.json", "{}")):
            with open(os.path.join(d, name), "w") as f:
                f.write(body)
        assert report.load_bench(d) == {"pr": [{"cpu": "X"}, {"cpu": "Y"}], "base": [{}, {}]}

def test_load_gauntlet_reads_filenames():
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "nnue-base-2300.jsonl"), "w") as f:
            f.write('{"anchor": 2300, "score": 1.0}\n{"anchor": 2300, "score": 0.5}\n')
        assert report.load_gauntlet(d) == {("nnue", "base"): {2300: [1.0, 0.5]}}

def test_load_gauntlet_skips_bad_lines_and_names():
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "salmon-pr-1800.jsonl"), "w") as f:
            f.write('{"anchor": 1800, "score": 1.0}\n{"anchor": 18\n{"anchor": 1800}\n')
        open(os.path.join(d, "stray.jsonl"), "w").close()
        open(os.path.join(d, "notes.txt"), "w").close()
        os.mkdir(os.path.join(d, "salmon-pr-1800-pgn"))  #gauntlet.py's PGNs sit beside the jsonl
        with open(os.path.join(d, "salmon-pr-1800-pgn", "1800-g001.pgn"), "w") as f:
            f.write('[Result "1-0"]\n\n1. e4 1-0\n')
        assert report.load_gauntlet(d) == {("salmon", "pr"): {1800: [1.0]}}

def test_render_nnue():
    g = {(("nnue", ref)): {a: _scores(2, 1) for a in ANCHORS} for ref in ("pr", "base")}
    g[("nnue", "pr")][ANCHORS[0]] = [1.0, 0.5]  #a draw keeps its half point
    bench = {"pr": [{"nnue": {"sims_per_s": 50000.0, "signature": "b"}, "cpu": "X"}],
             "base": [{"nnue": {"sims_per_s": 40000.0, "signature": "a"}, "cpu": "X"}]}
    md, ok = report.render(["nnue"], g, bench, 2, "abc1234")
    assert ok and "### SalmonNNUE (Rust, 1 s/move)" in md and "### Salmon (" not in md
    assert "+25%" in md and "50.0k" in md and "changed (main a → PR b)" in md
    assert "%d 1/2" % ANCHORS[1] in md and "%d 1.5/2" % ANCHORS[0] in md and "Games: 12/12" in md

def test_render_pure():
    g = {("pure", ref): {a: _scores(2, 1) for a in matrix.ENGINES["pure"]["anchors"]} for ref in ("pr", "base")}
    bench = {"pr": [{"pure": {"nps": 50000.0, "nodes": 7}, "cpu": "X"}],
             "base": [{"pure": {"nps": 40000.0, "nodes": 9}, "cpu": "X"}]}
    md, ok = report.render(["pure"], g, bench, 2, "abc1234")
    assert ok and "### SalmonNNUEPure (1 s/move)" in md and "### Salmon (" not in md
    assert "Speed (nps" in md and "+25%" in md and "50.0k" in md
    assert "Fixed-depth-5 node count: changed (main 9 → PR 7)" in md and "Games: 12/12" in md

#An engine main doesn't have: its missing main numbers are no failure, but
#missing PR games still are
def test_render_new_engine():
    anchors = matrix.ENGINES["deep"]["anchors"]
    g = {("deep", "pr"): {a: _scores(2, 1) for a in anchors}}
    n = 2 * len(anchors)
    bench = {"pr": [{"deep": {"nps": 50000.0, "nodes": 7}, "cpu": "X"}], "base": [{}]}
    md, ok = report.render(["deep"], g, bench, 2, "abc1234", ["deep"])
    assert ok and "### DeepSalmon (1 s/move)" in md and "Games: %d/%d" % (n, n) in md, md
    assert "n/a (new engine)" in md and "main per anchor" not in md
    assert not report.render(["deep"], g, bench, 2, "abc1234")[1]
    g[("deep", "pr")][anchors[0]] = [1.0]
    assert not report.render(["deep"], g, bench, 2, "abc1234", ["deep"])[1]

#Returns (exit code, comment markdown) of the command the workflow runs
def _cli(d, engines):
    out = os.path.join(d, "report.md")
    r = subprocess.run(
        [sys.executable, SCRIPT, "--engines", json.dumps(engines),
         "--results", os.path.join(d, "results"), "--bench-dir", os.path.join(d, "bench"),
         "--sha", "abc1234def", "--out", out],
        capture_output=True, text=True, timeout=30)
    assert os.path.exists(out), r.stderr
    with open(out, encoding="utf-8") as f:
        return r.returncode, f.read()

def test_cli_reads_artifacts_and_exit_status_follows_them():
    with tempfile.TemporaryDirectory() as d:
        os.mkdir(os.path.join(d, "results"))
        os.mkdir(os.path.join(d, "bench"))
        for ref in ("pr", "base"):
            for a in ANCHORS:
                with open(os.path.join(d, "results", "salmon-%s-%d.jsonl" % (ref, a)), "w") as f:
                    f.write('{"score": 0.5}\n' * matrix.GAMES_PER_JOB)
            with open(os.path.join(d, "bench", "bench-%s-1-salmon.json" % ref), "w") as f:
                json.dump({"salmon": {"nps": 1000.0, "nodes": 1}}, f)
        status, md = _cli(d, ["salmon"])
        n = 6 * matrix.GAMES_PER_JOB
        assert status == 0 and "abc1234\n" in md and "Games: %d/%d" % (n, n) in md
        os.remove(os.path.join(d, "results", "salmon-pr-%d.jsonl" % ANCHORS[1]))
        status, md = _cli(d, ["salmon"])
        assert status == 1 and "Failed" in md

def test_cli_without_artifacts():
    with tempfile.TemporaryDirectory() as d:
        status, md = _cli(d, [])  #neither directory exists when no engine changed
        assert status == 0 and "No engine changes" in md
        status, md = _cli(d, ["pure"])
        assert status == 1 and "Failed" in md

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
