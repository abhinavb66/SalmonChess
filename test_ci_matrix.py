import json
import os
import subprocess
import sys

from ci import matrix

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ci", "matrix.py")

#The output lines the `changes` job appends to GITHUB_OUTPUT
def _cli(diff):
    r = subprocess.run([sys.executable, SCRIPT], input=diff, capture_output=True,
                       text=True, check=True, timeout=30)
    return dict(l.split("=", 1) for l in r.stdout.splitlines())

def test_engine_files_map_to_engines():
    assert matrix.engines_touched(["Salmon.py"]) == ["salmon"]
    assert matrix.engines_touched(["nnue/mcts.py"]) == ["nnue"]
    #every engine searches in the Rust extension
    assert matrix.engines_touched(["rust/src/lib.rs"]) == ["salmon", "nnue", "pure"]
    assert matrix.engines_touched(["rust_minimax.py"]) == ["salmon"]
    assert matrix.engines_touched(["common.py"]) == ["salmon", "nnue", "pure"]
    assert matrix.engines_touched(["ci/report.py"]) == ["salmon", "nnue", "pure"]
    assert matrix.engines_touched(["openings.txt"]) == ["salmon", "nnue", "pure"]

def test_salmon_book_and_tablebase_touch_only_it():
    for p in ("book.py", "tablebase.py", "books/salmon_book.bin"):
        assert matrix.engines_touched([p]) == ["salmon"], p

def test_salmon_nnue_pure_own_files_touch_only_it():
    assert matrix.engines_touched(["SalmonNNUEPure.py"]) == ["pure"]
    assert matrix.engines_touched(["nnue/alphabeta.py"]) == ["pure"]
    assert matrix.engines_touched(["nnue/rust_alphabeta.py"]) == ["pure"]

#SalmonNNUEPure borrows minimax's helpers, eval's piece values and SalmonNNUE's net
def test_files_salmon_nnue_pure_shares_touch_both_engines():
    for p in ("minimax.py", "eval.py"):
        assert matrix.engines_touched([p]) == ["salmon", "pure"], p
    for p in ("SalmonNNUE.py", "nnue/network.py", "nnue/rust_engine.py", "nets/salmon_nnue_v3.npz", "nets/README.md"):
        assert matrix.engines_touched([p]) == ["nnue", "pure"], p

def test_docs_and_training_touch_no_engine():
    assert matrix.engines_touched(["README.md", "CLAUDE.md", "UI/server.py",
                                   "nnue/training/train.py", "test_eval.py"]) == []

def test_matrix_shape():
    m = matrix.gauntlet_matrix(["salmon", "nnue"])
    assert len(m) == 12
    assert {"engine": "salmon", "ref": "base", "anchor": 2500, "script": "Salmon.py"} in m
    #a rating depends on the opponents, so only a shared set makes engines comparable
    for engine in matrix.ENGINES:
        assert [j["anchor"] for j in matrix.gauntlet_matrix([engine]) if j["ref"] == "pr"] == [2300, 2500, 2700]
    assert all(j["script"] == "SalmonNNUEPure.py" for j in matrix.gauntlet_matrix(["pure"]))
    assert matrix.gauntlet_matrix([]) == []

def test_cli_prints_outputs_for_a_diff():
    out = _cli("SalmonNNUEPure.py\n\n  README.md  \n")
    assert sorted(out) == ["engines", "games", "matrix"]
    assert out["engines"] == '["pure"]'
    assert json.loads(out["matrix"]) == matrix.gauntlet_matrix(["pure"])
    assert out["games"] == str(matrix.GAMES_PER_JOB)

def test_cli_empty_diff():
    #the workflow compares these strings with '[]'
    out = _cli("")
    assert out["engines"] == "[]" and out["matrix"] == "[]"

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
