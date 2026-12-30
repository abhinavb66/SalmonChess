import chess
import cozy_chess as cc

from ci import bench

def _men(board):
    return len(board.piece_map())

def test_positions_are_varied_and_playable():
    boards = [chess.Board(f) if f else chess.Board() for f in bench.FENS]
    assert len(boards) >= 6 and len({b.epd() for b in boards}) == len(boards)
    for b in boards:
        assert b.is_valid() and not b.is_game_over(), b.fen()
        #a mate in one ends the search at once, so the position measures nothing
        for move in b.legal_moves:
            b.push(move)
            mate = b.is_checkmate()
            b.pop()
            assert not mate, b.fen()
    assert sum(_men(b) <= 14 for b in boards) >= 2                 #endgames
    assert sum(_men(b) > 14 and bool(b.queens) and b.epd() != chess.Board().epd()
               for b in boards) >= 3                                    #beyond the start

class _Search:
    def __init__(self):
        self.seen = []

    def bestMove(self, board, depth, time):
        self.seen.append((board.hash(), depth))
        self.nodes = len(self.seen)

def test_alphabeta_searches_every_position():
    search = _Search()
    old, bench.REPS = bench.REPS, 1
    try:
        out = bench.bench_alphabeta(search)
    finally:
        bench.REPS = old
    assert [h for h, _ in search.seen] == [b.hash() for b in bench.boards()]
    assert out["nodes"] == sum(range(1, len(bench.FENS) + 1))

#rust_engine and its engine; `moved` is a position whose search result differs
class _Nnue:
    def __init__(self, moved=None):
        self.moved = moved

    def bestMove(self, board, time, engine, max_sims):
        return "a2a4" if str(board) == self.moved else "a2a3"

    def root_stats(self, fen, history, sims):
        return [("a2a3", 9 if fen == self.moved else 1, 0.0)]

class _OldTree:  #main may have a salmon_nnue_rs without root_stats
    pass

def test_nnue_signature_covers_every_position():
    same = bench.nnue_signature(_Nnue(), _Nnue())
    for b in bench.boards():
        assert bench.nnue_signature(_Nnue(str(b)), _OldTree()) != \
            bench.nnue_signature(_Nnue(), _OldTree()), str(b)
        stats_only = _Nnue(str(b))
        assert bench.nnue_signature(_Nnue(), stats_only) != same, str(b)

#SalmonNNUEPure is measured as it plays: in Rust, never the Python fallback
def test_pure_benchmarks_the_rust_search():
    from nnue import rust_alphabeta
    old = bench.REPS, bench.DEPTH, rust_alphabeta.AVAILABLE
    bench.REPS, bench.DEPTH = 1, 2
    try:
        if old[2]:
            assert bench.bench_pure()["nodes"] > 0
            assert rust_alphabeta.nodes > 0
        rust_alphabeta.AVAILABLE = False
        try:
            bench.bench_pure()
        except SystemExit:
            return
        raise AssertionError("benchmarked without the Rust search")
    finally:
        bench.REPS, bench.DEPTH, rust_alphabeta.AVAILABLE = old

#So is DeepSalmon, from a fresh start on every position so that the node count
#doesn't depend on what came before
def test_deep_benchmarks_the_rust_search():
    from nnue import rust_deep
    old = bench.REPS, bench.DEEP_DEPTH, rust_deep.AVAILABLE
    bench.DEEP_DEPTH = 5
    try:
        if old[2]:
            bench.REPS = 1
            once = bench.bench_deep()["nodes"]
            bench.REPS = 2
            assert bench.bench_deep()["nodes"] == once > 0
        rust_deep.AVAILABLE = False
        try:
            bench.bench_deep()
        except SystemExit:
            return
        raise AssertionError("benchmarked without the Rust search")
    finally:
        bench.REPS, bench.DEEP_DEPTH, rust_deep.AVAILABLE = old

#So is Salmon
def test_salmon_benchmarks_the_rust_search():
    import rust_minimax
    old = bench.REPS, bench.DEPTH, rust_minimax.AVAILABLE
    bench.REPS, bench.DEPTH = 1, 2
    try:
        if old[2]:
            assert bench.bench_salmon()["nodes"] > 0
            assert rust_minimax.nodes > 0
        rust_minimax.AVAILABLE = False
        try:
            bench.bench_salmon()
        except SystemExit:
            return
        raise AssertionError("benchmarked without the Rust search")
    finally:
        bench.REPS, bench.DEPTH, rust_minimax.AVAILABLE = old

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
