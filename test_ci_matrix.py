from ci import matrix

def test_engine_files_map_to_engines():
    assert matrix.engines_touched(["minimax.py"]) == ["salmon"]
    assert matrix.engines_touched(["rust/src/lib.rs", "nets/salmon_nnue_v3.npz"]) == ["nnue"]
    assert matrix.engines_touched(["nets/README.md"]) == ["nnue"]
    assert matrix.engines_touched(["common.py"]) == ["salmon", "nnue"]
    assert matrix.engines_touched(["ci/report.py"]) == ["salmon", "nnue"]

def test_docs_and_training_touch_no_engine():
    assert matrix.engines_touched(["README.md", "CLAUDE.md", "UI/server.py",
                                   "nnue/training/train.py", "test_eval.py"]) == []

def test_matrix_shape():
    m = matrix.gauntlet_matrix(["salmon", "nnue"])
    assert len(m) == 12
    assert {"engine": "salmon", "ref": "base", "anchor": 2000, "script": "Salmon.py"} in m
    assert matrix.gauntlet_matrix([]) == []

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
