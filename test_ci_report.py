import os
import tempfile

from ci import report

def _scores(n, wins):  #n games, `wins` of them won, rest lost
    return [1.0] * wins + [0.0] * (n - wins)

def test_render_full_report():
    g = {("salmon", "pr"): {a: _scores(4, 2) for a in (1800, 2000, 2200)},
         ("salmon", "base"): {a: _scores(4, 2) for a in (1800, 2000, 2200)}}
    bench = {"pr": {"salmon": {"nps": 40800.0, "nodes": 123}, "cpu": "X"},
             "base": {"salmon": {"nps": 40000.0, "nodes": 123}, "cpu": "X"}}
    md, ok = report.render(["salmon"], g, bench, 4, "abc1234")
    assert ok
    assert md.startswith("<!-- engine-ci-report -->")
    assert "### Salmon" in md and "SalmonNNUE" not in md
    assert "unchanged" in md and "+2%" in md
    assert "Games: 24/24" in md

def test_short_games_fail():
    g = {("salmon", "pr"): {1800: _scores(3, 1), 2000: _scores(4, 2), 2200: _scores(4, 2)},
         ("salmon", "base"): {a: _scores(4, 2) for a in (1800, 2000, 2200)}}
    bench = {"pr": {"salmon": {"nps": 1.0, "nodes": 1}}, "base": {"salmon": {"nps": 1.0, "nodes": 2}}}
    md, ok = report.render(["salmon"], g, bench, 4, "abc1234")
    assert not ok
    assert "Games: 23/24" in md
    assert "changed (main 2 → PR 1)" in md

def test_no_engines_passes():
    md, ok = report.render([], {}, {"pr": {}, "base": {}}, 4, "abc1234")
    assert ok and "No engine changes" in md

def test_missing_ref_renders_and_fails():
    g = {("salmon", "pr"): {a: _scores(4, 2) for a in (1800, 2000, 2200)}}
    md, ok = report.render(["salmon"], g, {"pr": {}, "base": {}}, 4, "abc1234")
    assert not ok and "n/a" in md and "Games: 12/24" in md

def test_load_gauntlet_reads_filenames():
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "nnue-base-2300.jsonl"), "w") as f:
            f.write('{"anchor": 2300, "score": 1.0}\n{"anchor": 2300, "score": 0.5}\n')
        assert report.load_gauntlet(d) == {("nnue", "base"): {2300: [1.0, 0.5]}}

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
