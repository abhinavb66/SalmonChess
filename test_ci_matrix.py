from ci import matrix

def test_engine_files_map_to_engines():
    assert matrix.engines_touched(["Salmon.py"]) == ["salmon"]
    assert matrix.engines_touched(["rust/src/lib.rs", "nnue/mcts.py"]) == ["nnue"]
    assert matrix.engines_touched(["common.py"]) == ["salmon", "nnue", "pure"]
    assert matrix.engines_touched(["ci/report.py"]) == ["salmon", "nnue", "pure"]

def test_salmon_pure_own_files_touch_only_it():
    assert matrix.engines_touched(["SalmonPure.py"]) == ["pure"]
    assert matrix.engines_touched(["nnue/alphabeta.py"]) == ["pure"]

#SalmonPure borrows minimax's helpers, eval's piece values and SalmonNNUE's net
def test_files_salmon_pure_shares_touch_both_engines():
    for p in ("minimax.py", "eval.py"):
        assert matrix.engines_touched([p]) == ["salmon", "pure"], p
    for p in ("SalmonNNUE.py", "nnue/network.py", "nets/salmon_nnue_v3.npz", "nets/README.md"):
        assert matrix.engines_touched([p]) == ["nnue", "pure"], p

def test_docs_and_training_touch_no_engine():
    assert matrix.engines_touched(["README.md", "CLAUDE.md", "UI/server.py",
                                   "nnue/training/train.py", "test_eval.py"]) == []

def test_matrix_shape():
    m = matrix.gauntlet_matrix(["salmon", "nnue"])
    assert len(m) == 12
    assert {"engine": "salmon", "ref": "base", "anchor": 2000, "script": "Salmon.py"} in m
    assert {"engine": "pure", "ref": "pr", "anchor": 2000, "script": "SalmonPure.py"} \
        in matrix.gauntlet_matrix(["pure"])
    assert matrix.gauntlet_matrix([]) == []

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
