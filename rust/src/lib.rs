//Rust hot loops for the engines, exposed to Python as the `salmon_nnue_rs`
//extension module: PUCT MCTS for SalmonNNUE (mirrors nnue/mcts.py), and one
//alpha-beta for Salmon (mirrors minimax.py and eval.py) and SalmonNNUEPure
//(mirrors nnue/alphabeta.py), over NNUE inference (nnue/network.py). Semantics
//match exactly so the Python behavioral tests transfer. DeepSalmon has a search of
//its own (mirrors nnue/deep.py).

mod ab;
mod classic;
mod deep;
mod mcts;
mod net;
mod uci;
mod valuenet;

use std::sync::Mutex;

use cozy_chess::Board;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;

use ab::Evaluator;
use classic::Classic;
use mcts::TreeCache;
use net::{Accumulator, Net};
use valuenet::ValueNet;

fn parse_board(fen: &str) -> PyResult<Board> {
    Board::from_fen(fen, false).map_err(|e| PyValueError::new_err(format!("bad fen: {:?}", e)))
}

//Zobrist hash of a position (cozy's board.hash()), for history-parity checks.
#[pyfunction]
fn zobrist_hash(fen: &str) -> PyResult<u64> {
    Ok(parse_board(fen)?.hash())
}

//Legal moves as standard-UCI strings, in cozy's generation order.
#[pyfunction]
fn legal_moves_uci(fen: &str) -> PyResult<Vec<String>> {
    let board = parse_board(fen)?;
    Ok(uci::legal_moves(&board)
        .into_iter()
        .map(|mv| uci::to_uci(&board, mv))
        .collect())
}

//Hands a search's reports to Python, taking the GIL only for the call. A
//callback that raises is not called again, and the search carries on.
struct Reports(Option<Py<PyAny>>);

impl Reports {
    fn send<A>(&mut self, args: A)
    where
        A: for<'py> pyo3::call::PyCallArgs<'py>,
    {
        if let Some(callback) = &self.0 {
            if Python::attach(|py| callback.call1(py, args).is_err()) {
                self.0 = None;
            }
        }
    }

    fn depth(&mut self, i: ab::Iteration) {
        self.send((i.depth, i.score, i.nodes, i.pv));
    }
}

//Salmon's search (ab.rs over classic.rs). Returns (uci, score, nodes, depth)
//for the deepest completed iteration. GIL released for the whole search.
#[pyfunction]
#[pyo3(signature = (fen, history, max_depth, movetime_s, report=None))]
fn search_classic(
    py: Python<'_>, fen: &str, history: Vec<u64>, max_depth: u32, movetime_s: f64,
    report: Option<Py<PyAny>>,
) -> PyResult<(String, i32, u64, u32)> {
    let board = parse_board(fen)?;
    let r = py.detach(|| {
        let listening = report.is_some();
        let mut reports = Reports(report);
        let mut each = |i| reports.depth(i);
        let each: Option<&mut dyn FnMut(ab::Iteration)> =
            if listening { Some(&mut each) } else { None };
        ab::best_move(&Classic, &board, &history, max_depth, movetime_s, true, each)
    });
    Ok((r.best_uci, r.score, r.nodes, r.depth))
}

//Parity hook: minimax.negamax with a full window, as (score, nodes).
#[pyfunction]
#[pyo3(signature = (fen, history, depth, delta, use_tt, tt_limit=ab::TT_LIMIT))]
fn classic_value(
    py: Python<'_>, fen: &str, history: Vec<u64>, depth: u32, delta: bool, use_tt: bool,
    tt_limit: usize,
) -> PyResult<(i32, u64)> {
    let board = parse_board(fen)?;
    Ok(py.detach(|| {
        let mut search = ab::Search::new(&Classic, &history, delta, use_tt, true, tt_limit);
        let score = search.value(&board, depth);
        (score, search.nodes)
    }))
}

//Parity hook: the White-relative evaluation after `moves`, carried
//incrementally from `fen`.
#[pyfunction]
fn classic_eval(fen: &str, moves: Vec<String>) -> PyResult<i32> {
    let mut board = parse_board(fen)?;
    let mut state = Classic.root(&board);
    for uci_str in moves {
        let mv = find_move(&board, &uci_str)?;
        let mut after = board.clone();
        after.play_unchecked(mv);
        state = Classic.child(&state, &board, mv, &after);
        board = after;
    }
    Ok(Classic.white_score(&state, &board))
}

//Test hook: deep.rs's static exchange evaluation of a move.
#[pyfunction]
fn see_ge(fen: &str, uci_move: &str, threshold: i32) -> PyResult<bool> {
    let board = parse_board(fen)?;
    Ok(deep::see_ge(&board, find_move(&board, uci_move)?, threshold))
}

fn find_move(board: &Board, uci_str: &str) -> PyResult<cozy_chess::Move> {
    uci::legal_moves(board)
        .into_iter()
        .find(|&m| uci::to_uci(board, m) == uci_str)
        .ok_or_else(|| PyValueError::new_err(format!("illegal move {}", uci_str)))
}

#[pyclass(frozen)]
struct RustEngine {
    net: Net,
    //Tree carried across searches when `tree_reuse` (promoted when the new
    //position is a played-move + one-reply continuation of the last search).
    tree_reuse: bool,
    cache: Mutex<Option<TreeCache>>,
}

#[pymethods]
impl RustEngine {
    //Weights are little-endian f32 byte buffers; v_b is an f64 scalar. `quant`
    //enables int8 inference for the L1/policy matmuls (approximate — see
    //net.rs); the default false keeps exact f32 parity with the NumPy path.
    #[new]
    #[pyo3(signature = (ft_w, ft_b, l1_w, l1_b, v_w, v_b, p_w, p_b, quant=false, tree_reuse=false))]
    fn new(
        ft_w: Vec<u8>, ft_b: Vec<u8>, l1_w: Vec<u8>, l1_b: Vec<u8>, v_w: Vec<u8>, v_b: f64,
        p_w: Vec<u8>, p_b: Vec<u8>, quant: bool, tree_reuse: bool,
    ) -> PyResult<Self> {
        let net = Net::from_bytes(&ft_w, &ft_b, &l1_w, &l1_b, &v_w, v_b, &p_w, &p_b, quant)
            .map_err(PyValueError::new_err)?;
        Ok(RustEngine { net, tree_reuse, cache: Mutex::new(None) })
    }

    //Best move by MCTS. Returns (uci, simulations run this call). GIL released
    //for the whole search (RustEngine is frozen; the cache is behind a Mutex,
    //which is not held while searching, so a report may call back in).
    #[pyo3(signature = (fen, history, movetime_s, max_sims, report=None))]
    fn search(
        &self, py: Python<'_>, fen: &str, history: Vec<u64>, movetime_s: f64,
        max_sims: Option<u64>, report: Option<Py<PyAny>>,
    ) -> PyResult<(String, u64)> {
        py.detach(|| {
            let mut cache = self.cache.lock().unwrap().take();
            let listening = report.is_some();
            let mut reports = Reports(report);
            let mut each = |p: mcts::Progress| reports.send((p.sims, p.pv, p.candidates));
            let each: Option<&mut dyn FnMut(mcts::Progress)> =
                if listening { Some(&mut each) } else { None };
            let result = mcts::search(&self.net, fen, &history, movetime_s, max_sims,
                                      &mut cache, self.tree_reuse, each);
            *self.cache.lock().unwrap() = cache;
            result
        })
        .map(|r| (r.best_uci, r.sims))
        .map_err(PyValueError::new_err)
    }

    //SalmonNNUEPure's alpha-beta (ab.rs). Returns (uci, score, nodes, depth) for
    //the deepest completed iteration. GIL released for the whole search.
    #[pyo3(signature = (fen, history, max_depth, movetime_s, report=None))]
    fn search_ab(
        &self, py: Python<'_>, fen: &str, history: Vec<u64>, max_depth: u32, movetime_s: f64,
        report: Option<Py<PyAny>>,
    ) -> PyResult<(String, i32, u64, u32)> {
        let board = parse_board(fen)?;
        let r = py.detach(|| {
            let listening = report.is_some();
            let mut reports = Reports(report);
            let mut each = |i| reports.depth(i);
            let each: Option<&mut dyn FnMut(ab::Iteration)> =
                if listening { Some(&mut each) } else { None };
            ab::best_move(&self.net, &board, &history, max_depth, movetime_s, false, each)
        });
        Ok((r.best_uci, r.score, r.nodes, r.depth))
    }

    //Parity hook: alphabeta.negamax with a full window, as (score, nodes).
    #[pyo3(signature = (fen, history, depth, delta, use_tt, tt_limit=ab::TT_LIMIT))]
    #[allow(clippy::too_many_arguments)]
    fn ab_value(
        &self, py: Python<'_>, fen: &str, history: Vec<u64>, depth: u32, delta: bool,
        use_tt: bool, tt_limit: usize,
    ) -> PyResult<(i32, u64)> {
        let board = parse_board(fen)?;
        Ok(py.detach(|| {
            let mut search =
                ab::Search::new(&self.net, &history, delta, use_tt, false, tt_limit);
            let score = search.value(&board, depth);
            (score, search.nodes)
        }))
    }

    //Parity hook: Net.eval_cp of the child after `uci_move`, reached
    //incrementally, from the child's side to move.
    fn ab_eval_after(&self, fen: &str, uci_move: &str) -> PyResult<i32> {
        let board = parse_board(fen)?;
        let mv = uci::legal_moves(&board)
            .into_iter()
            .find(|&m| uci::to_uci(&board, m) == uci_move)
            .ok_or_else(|| PyValueError::new_err(format!("illegal move {}", uci_move)))?;
        let mut after = board.clone();
        after.play_unchecked(mv);
        let acc = self.net.child(&self.net.root(&board), &board, mv, &after);
        Ok(self.net.eval(&acc, &after))
    }

    //Test/debug hook: (arena_len, root_visits) of the tree cached by the last
    //search, or None (reuse disabled / no search yet).
    fn cache_stats(&self) -> Option<(usize, u32)> {
        self.cache.lock().unwrap().as_ref().map(TreeCache::stats)
    }

    //Test hook: (visits, children, evaluated) of every node in the cached tree.
    fn cache_tree(&self) -> Vec<(u32, u8, bool)> {
        self.cache.lock().unwrap().as_ref().map_or(vec![], TreeCache::nodes)
    }

    //Test hook: (simulations, nodes, stored states) of a cold search.
    #[pyo3(signature = (fen, sims, max_nodes=mcts::MAX_NODES))]
    fn tree_size(
        &self, py: Python<'_>, fen: &str, sims: u64, max_nodes: usize,
    ) -> PyResult<(u64, usize, usize)> {
        py.detach(|| mcts::tree_size(&self.net, fen, sims, max_nodes))
            .map_err(PyValueError::new_err)
    }

    //Repetition-test hook: root children (uci, visits, value_sum) after `sims`
    //simulations.
    #[pyo3(signature = (fen, history, sims, max_nodes=mcts::MAX_NODES))]
    fn root_stats(
        &self, py: Python<'_>, fen: &str, history: Vec<u64>, sims: u64, max_nodes: usize,
    ) -> PyResult<Vec<(String, u32, f64)>> {
        py.detach(|| mcts::root_child_stats(&self.net, fen, &history, sims, max_nodes))
            .map_err(PyValueError::new_err)
    }

    //Parity/debug: play the given UCI moves advancing the accumulator
    //INCREMENTALLY (exercising Accumulator::play incl. the castling fallback),
    //then return the value. Compared against eval_debug (full recompute) in
    //tests to catch incremental-update bugs.
    fn eval_after_moves(&self, fen: &str, moves: Vec<String>) -> PyResult<f64> {
        let mut board = parse_board(fen)?;
        let mut acc = Accumulator::from_board(&self.net, &board);
        for uci_str in moves {
            let mv = uci::legal_moves(&board)
                .into_iter()
                .find(|&m| uci::to_uci(&board, m) == uci_str)
                .ok_or_else(|| PyValueError::new_err(format!("illegal move {}", uci_str)))?;
            let mut after = board.clone();
            after.play_unchecked(mv);
            acc = acc.play(&self.net, &board, mv, &after);
            board = after;
        }
        let (value, _) = self.net.value_and_x(&acc, board.side_to_move());
        Ok(value)
    }

    //Parity/debug: the (0,1) value and per-move blended priors exactly as
    //mcts._expand computes them, keyed by standard-UCI move string.
    fn eval_debug(&self, fen: &str) -> PyResult<(f64, Vec<(String, f64)>)> {
        let board = parse_board(fen)?;
        let acc = Accumulator::from_board(&self.net, &board);
        let (value, x) = self.net.value_and_x(&acc, board.side_to_move());
        let moves = uci::legal_moves(&board);
        let priors = self.net.move_priors(&board, &moves, &x);
        let out = moves
            .iter()
            .zip(priors.iter())
            .map(|(&m, &p)| (uci::to_uci(&board, m), p))
            .collect();
        Ok((value, out))
    }
}

//DeepSalmon's search (deep.rs) over its own network, or over Salmon's evaluation
//without one. It keeps what it learned from one search to the next.
#[pyclass(frozen)]
struct DeepEngine {
    net: Option<ValueNet>,
    table_mb: usize,
    selective: bool,
    //Taken for the length of a search, so that a report may call back in.
    engine: Mutex<Option<deep::Engine>>,
}

impl DeepEngine {
    fn with<T>(&self, search: impl FnOnce(&mut deep::Engine) -> T) -> T {
        let taken = self.engine.lock().unwrap().take();
        let mut engine = taken.unwrap_or_else(|| deep::Engine::new(self.table_mb, self.selective));
        let result = search(&mut engine);
        *self.engine.lock().unwrap() = Some(engine);
        result
    }
}

#[pymethods]
impl DeepEngine {
    //`net` is ValueNet::new's arrays as little-endian bytes. `portable` leaves out the
    //AVX2 code, for the tests.
    #[new]
    #[pyo3(signature = (net, table_mb=64, selective=true, portable=false))]
    fn new(
        net: Option<(PyBackedBytes, PyBackedBytes, PyBackedBytes, PyBackedBytes)>,
        table_mb: usize, selective: bool, portable: bool,
    ) -> PyResult<Self> {
        fn shorts(bytes: &[u8]) -> Vec<i16> {
            bytes.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect()
        }
        fn longs(bytes: &[u8]) -> Vec<i64> {
            bytes.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect()
        }
        let net = match net {
            Some((inputs, bias, outputs, output_bias)) => Some(
                ValueNet::new(
                    &shorts(&inputs), &shorts(&bias), &shorts(&outputs), &longs(&output_bias), portable,
                )
                .ok_or_else(|| PyValueError::new_err("the net's weights have the wrong size or are too large"))?,
            ),
            None => None,
        };
        Ok(DeepEngine { net, table_mb, selective, engine: Mutex::new(None) })
    }

    //Forgets everything earlier searches learned.
    fn clear(&self) {
        *self.engine.lock().unwrap() = None;
    }

    //Returns (uci, score, nodes, depth) for the deepest completed iteration. GIL
    //released for the whole search.
    #[pyo3(signature = (fen, history, max_depth, movetime_s, report=None))]
    fn search(
        &self, py: Python<'_>, fen: &str, history: Vec<u64>, max_depth: u32, movetime_s: f64,
        report: Option<Py<PyAny>>,
    ) -> PyResult<(String, i32, u64, u32)> {
        let board = parse_board(fen)?;
        let r = py.detach(|| {
            let listening = report.is_some();
            let mut reports = Reports(report);
            let mut each = |i| reports.depth(i);
            let each: Option<&mut dyn FnMut(ab::Iteration)> =
                if listening { Some(&mut each) } else { None };
            self.with(|engine| match &self.net {
                Some(net) => engine.best_move(net, &board, &history, max_depth, movetime_s, each),
                None => engine.best_move(&Classic, &board, &history, max_depth, movetime_s, each),
            })
        });
        Ok((r.best_uci, r.score, r.nodes, r.depth))
    }

    //Test hook: the evaluation in centipawns, for the side to move, after `moves`,
    //carried along move by move.
    fn eval_after(&self, fen: &str, moves: Vec<String>) -> PyResult<i32> {
        fn walk<E: Evaluator>(eval: &E, mut board: Board, moves: &[String]) -> PyResult<i32> {
            let mut state = eval.root(&board);
            for name in moves {
                let mv = find_move(&board, name)?;
                let mut after = board.clone();
                after.play_unchecked(mv);
                state = eval.child(&state, &board, mv, &after);
                board = after;
            }
            Ok(eval.eval(&state, &board))
        }
        let board = parse_board(fen)?;
        match &self.net {
            Some(net) => walk(net, board, &moves),
            None => walk(&Classic, board, &moves),
        }
    }

    //Test hook: full-window value of the position at a fixed depth, as (score, nodes).
    fn value(
        &self, py: Python<'_>, fen: &str, history: Vec<u64>, depth: u32,
    ) -> PyResult<(i32, u64)> {
        let board = parse_board(fen)?;
        Ok(py.detach(|| {
            self.with(|engine| match &self.net {
                Some(net) => engine.value(net, &board, &history, depth),
                None => engine.value(&Classic, &board, &history, depth),
            })
        }))
    }
}

#[pymodule]
fn salmon_nnue_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__doc__", "Rust searches and NNUE inference for the SalmonChess engines")?;
    m.add("TT_LIMIT", ab::TT_LIMIT)?;
    m.add("REPORTS", true)?;        //the searches take a report callback
    m.add_function(wrap_pyfunction!(zobrist_hash, m)?)?;
    m.add_function(wrap_pyfunction!(legal_moves_uci, m)?)?;
    m.add_function(wrap_pyfunction!(search_classic, m)?)?;
    m.add_function(wrap_pyfunction!(classic_value, m)?)?;
    m.add_function(wrap_pyfunction!(classic_eval, m)?)?;
    m.add_function(wrap_pyfunction!(see_ge, m)?)?;
    m.add_class::<RustEngine>()?;
    m.add_class::<DeepEngine>()?;
    Ok(())
}
