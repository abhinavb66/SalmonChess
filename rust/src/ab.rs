//The alpha-beta shared by Salmon and SalmonNNUEPure, a faithful transcription of
//minimax.py and nnue/alphabeta.py: fail-soft negamax, quiescence with delta
//pruning, a transposition table, killer/history ordering and iterative
//deepening. Node counts and tie-breaks match the Python searches, so any change
//here belongs there too. The two differ in their evaluator and in principal
//variation search, which only Salmon has.

use std::cmp::Reverse;
use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::time::{Duration, Instant};

use cozy_chess::{Board, Color, Move, Piece};

use crate::mcts::{repeated_positions, SeenSet, U64Hasher};
use crate::net::{Accumulator, Net};
use crate::uci::{self, Terminal};

const MATE: i32 = 1_000_000;
const MATE_THRESHOLD: i32 = MATE - 1000;
pub const INF: i32 = MATE + 1;
const DELTA_MARGIN: i32 = 200;
const LAZY_MARGIN: i32 = 150;
const MAX_PLY: usize = 256;
const EVAL_CLAMP: f64 = 10000.0;

pub trait Evaluator {
    //Whatever is threaded down the tree to evaluate a position.
    type State: Clone;
    fn root(&self, board: &Board) -> Self::State;
    fn child(&self, state: &Self::State, before: &Board, mv: Move, after: &Board) -> Self::State;
    //`child`, written over an old state.
    fn advance(
        &self, state: &Self::State, before: &Board, mv: Move, after: &Board, next: &mut Self::State,
    ) {
        *next = self.child(state, before, mv, after);
    }
    //Centipawns from the view of the side to move on `board`, whose state it is.
    fn eval(&self, state: &Self::State, board: &Board) -> i32;
    //The part of `eval` that costs nothing, usually within LAZY_MARGIN of it, if
    //there is one.
    fn rough(&self, _state: &Self::State, _stm: Color) -> Option<i32> {
        None
    }
}

impl Evaluator for Net {
    type State = Accumulator;

    fn root(&self, board: &Board) -> Accumulator {
        Accumulator::from_board(self, board)
    }

    fn child(&self, acc: &Accumulator, before: &Board, mv: Move, after: &Board) -> Accumulator {
        acc.play(self, before, mv, after)
    }

    //Net.eval_cp: round half to even, as Python's round() does.
    fn eval(&self, acc: &Accumulator, board: &Board) -> i32 {
        let (logit, _) = self.value_logit_and_x(acc, board.side_to_move());
        (400.0 * logit).round_ties_even().clamp(-EVAL_CLAMP, EVAL_CLAMP) as i32
    }
}

struct Timeout;

#[derive(Clone, Copy)]
enum Bound {
    Exact,
    Lower,
    Upper,
}

#[derive(Clone, Copy)]
struct Entry {
    depth: u32,
    value: i32,
    bound: Bound,
    mv: Option<Move>,
}

//Most positions the transposition table holds (minimax.TT_LIMIT), about 300 MB.
//Below the 7,340,032 that a HashMap of 2^23 buckets holds: at exactly that many,
//even replacing an entry doubles its memory.
pub const TT_LIMIT: usize = 7_000_000;

//minimax.Table: when full, it forgets the shallowest searches.
struct Table {
    entries: HashMap<u64, Entry, BuildHasherDefault<U64Hasher>>,
    limit: usize,
}

impl Table {
    fn with_limit(limit: usize) -> Self {
        Table { entries: HashMap::default(), limit }
    }

    fn get(&self, h: u64) -> Option<Entry> {
        self.entries.get(&h).copied()
    }

    fn store(&mut self, h: u64, entry: Entry) {
        if self.entries.len() >= self.limit && !self.entries.contains_key(&h) {
            self.forget_shallow();
        }
        self.entries.insert(h, entry);
    }

    fn forget_shallow(&mut self) {
        let mut shallow = 1;
        while self.entries.values().filter(|e| e.depth > shallow).count() > self.limit / 2 {
            shallow += 1;
        }
        //Refilled rather than retain(), whose leftovers could make the map grow.
        let kept: Vec<(u64, Entry)> =
            self.entries.iter().filter(|(_, e)| e.depth > shallow).map(|(&h, &e)| (h, e)).collect();
        self.entries.clear();
        self.entries.extend(kept);
    }
}

pub(crate) fn piece_value(p: Piece) -> i32 {
    match p {
        Piece::Pawn => 100,
        Piece::Knight => 325,
        Piece::Bishop => 330,
        Piece::Rook => 500,
        Piece::Queen => 900,
        Piece::King => 20000,
    }
}

//En passant has an empty destination; its victim is a pawn.
fn victim_value(board: &Board, mv: Move) -> i32 {
    board.piece_on(mv.to).map_or(piece_value(Piece::Pawn), piece_value)
}

fn is_noisy(board: &Board, mv: Move) -> bool {
    uci::is_capture(board, mv) || mv.promotion.is_some()
}

fn mvv_lva(board: &Board, mv: Move) -> i32 {
    let victim = if uci::is_capture(board, mv) { victim_value(board, mv) } else { 0 };
    let attacker = piece_value(board.piece_on(mv.from).unwrap());
    let promo = mv.promotion.map_or(0, |p| piece_value(p) - piece_value(Piece::Pawn));
    10 * victim - attacker + promo
}

fn evaluate_terminal(board: &Board, ply: usize) -> Option<i32> {
    uci::terminal_result(board).map(|t| match t {
        Terminal::Loss => -(MATE - ply as i32),
        Terminal::Draw => 0,
    })
}

fn tt_store_score(score: i32, ply: usize) -> i32 {
    if score >= MATE_THRESHOLD {
        score + ply as i32
    } else if score <= -MATE_THRESHOLD {
        score - ply as i32
    } else {
        score
    }
}

fn tt_load_score(score: i32, ply: usize) -> i32 {
    if score >= MATE_THRESHOLD {
        score - ply as i32
    } else if score <= -MATE_THRESHOLD {
        score + ply as i32
    } else {
        score
    }
}

fn play(board: &Board, mv: Move) -> Board {
    let mut child = board.clone();
    child.play_unchecked(mv);
    child
}

//One search's mutable state; a fresh one per call, like alphabeta.reset().
pub struct Search<'a, E: Evaluator> {
    eval: &'a E,
    pub nodes: u64,
    tt: Table,
    killers: [[Option<Move>; 2]; MAX_PLY],
    history: [[[u64; 64]; 6]; 2],
    seen: SeenSet,
    deadline: Option<Instant>,
    delta: bool,
    use_tt: bool,
    pvs: bool,
}

impl<'a, E: Evaluator> Search<'a, E> {
    pub fn new(
        eval: &'a E, game: &[u64], delta: bool, use_tt: bool, pvs: bool, tt_limit: usize,
    ) -> Self {
        Search {
            eval,
            nodes: 0,
            tt: Table::with_limit(tt_limit),
            killers: [[None; 2]; MAX_PLY],
            history: [[[0; 64]; 6]; 2],
            seen: repeated_positions(game),
            deadline: None,
            delta,
            use_tt,
            pvs,
        }
    }

    //minimax.principal_variation: the root move, then the table's best moves.
    fn principal_variation(&self, board: &Board, mut mv: Move, length: u32) -> Vec<String> {
        let mut board = board.clone();
        let mut line = Vec::new();
        let mut seen = Vec::new();
        loop {
            line.push(uci::to_uci(&board, mv));
            seen.push(board.hash());
            board.play_unchecked(mv);
            if line.len() >= length as usize || seen.contains(&board.hash()) {
                return line;
            }
            match self.tt.get(board.hash()) {
                Some(Entry { mv: Some(next), bound: Bound::Exact | Bound::Lower, .. })
                    if uci::legal_moves(&board).contains(&next) => mv = next,
                _ => return line,
            }
        }
    }

    fn history_slot(&mut self, board: &Board, mv: Move) -> &mut u64 {
        let piece = board.piece_on(mv.from).unwrap();
        &mut self.history[board.side_to_move() as usize][piece as usize][mv.to as usize]
    }

    //Hint move (TT/PV), captures/promotions by MVV-LVA, killers, then history.
    //The sort is stable, so ties keep generation order as Python's sorted does.
    fn ordered_moves(&mut self, board: &Board, hint: Option<Move>, ply: Option<usize>) -> Vec<Move> {
        let killers = match ply {
            Some(p) if p < MAX_PLY => self.killers[p],
            _ => [None; 2],
        };
        let mut moves = uci::legal_moves(board);
        moves.sort_by_cached_key(|&m| {
            Reverse(if hint == Some(m) {
                3_000_000
            } else if is_noisy(board, m) {
                2_000_000 + mvv_lva(board, m)
            } else if killers.contains(&Some(m)) {
                1_000_000
            } else {
                (*self.history_slot(board, m)).min(999_999) as i32
            })
        });
        moves
    }

    fn check_time(&self) -> Result<(), Timeout> {
        match self.deadline {
            Some(d) if Instant::now() >= d => Err(Timeout),
            _ => Ok(()),
        }
    }

    fn child(&self, board: &Board, state: &E::State, mv: Move) -> (Board, E::State) {
        let after = play(board, mv);
        let next = self.eval.child(state, board, mv, &after);
        (after, next)
    }

    fn quiescence(
        &mut self, board: &Board, state: &E::State, mut alpha: i32, beta: i32, ply: usize,
    ) -> Result<i32, Timeout> {
        self.check_time()?;
        self.nodes += 1;

        if let Some(t) = evaluate_terminal(board, ply) {
            return Ok(t);
        }

        //In check there is no safe "do nothing" option, so search every evasion.
        if !board.checkers().is_empty() {
            let mut best = -INF;
            for mv in self.ordered_moves(board, None, None) {
                let (child, next) = self.child(board, state, mv);
                let score = -self.quiescence(&child, &next, -beta, -alpha, ply + 1)?;
                if score > best {
                    best = score;
                    alpha = alpha.max(best);
                }
                if alpha >= beta {
                    break;
                }
            }
            return Ok(best);
        }

        //Lazy evaluation, as minimax.quiescence explains.
        let rough = if self.delta { self.eval.rough(state, board.side_to_move()) } else { None };
        let (static_eval, mut best) = match rough {
            Some(r) if r - LAZY_MARGIN >= beta => return Ok(r - LAZY_MARGIN),
            Some(r) if r + LAZY_MARGIN <= alpha => (r, r + LAZY_MARGIN),
            _ => {
                let v = self.eval.eval(state, board);
                (v, v)
            }
        };
        alpha = alpha.max(best);
        if alpha >= beta {
            return Ok(best);
        }

        let mut captures = uci::legal_moves(board);
        captures.retain(|&m| is_noisy(board, m));
        captures.sort_by_cached_key(|&m| Reverse(mvv_lva(board, m)));
        for mv in captures {
            //Delta pruning: skip captures too small to raise alpha (never promotions).
            if self.delta
                && mv.promotion.is_none()
                && static_eval + victim_value(board, mv) + DELTA_MARGIN <= alpha
            {
                continue;
            }
            let (child, next) = self.child(board, state, mv);
            let score = -self.quiescence(&child, &next, -beta, -alpha, ply + 1)?;
            if score > best {
                best = score;
                alpha = alpha.max(best);
            }
            if alpha >= beta {
                break;
            }
        }
        Ok(best)
    }

    //A child's score from this node's side. Under principal variation search
    //(minimax._pvs) a later move is first tried with a null window, and searched
    //again only if it beats alpha without failing high.
    #[allow(clippy::too_many_arguments)]
    fn search_child(
        &mut self, child: &Board, state: &E::State, depth: u32, alpha: i32, beta: i32,
        first: bool, ply: usize,
    ) -> Result<i32, Timeout> {
        if self.pvs && !first {
            let score = -self.negamax(child, state, depth, -alpha - 1, -alpha, ply)?;
            if !(alpha < score && score < beta) {
                return Ok(score);
            }
        }
        Ok(-self.negamax(child, state, depth, -beta, -alpha, ply)?)
    }

    fn negamax(
        &mut self, board: &Board, state: &E::State, depth: u32, mut alpha: i32, beta: i32,
        ply: usize,
    ) -> Result<i32, Timeout> {
        self.check_time()?;
        self.nodes += 1;

        let h = board.hash();
        if self.seen.contains(&h) {
            return Ok(0); //repetition on the search path -> draw
        }
        if let Some(t) = evaluate_terminal(board, ply) {
            return Ok(t);
        }
        if depth == 0 {
            return self.quiescence(board, state, alpha, beta, ply);
        }

        let alpha_orig = alpha;
        let mut tt_move = None;
        if self.use_tt {
            if let Some(e) = self.tt.get(h) {
                tt_move = e.mv;
                if e.depth >= depth {
                    let val = tt_load_score(e.value, ply);
                    match e.bound {
                        Bound::Exact => return Ok(val),
                        Bound::Lower if val >= beta => return Ok(val),
                        Bound::Upper if val <= alpha => return Ok(val),
                        _ => {}
                    }
                }
            }
        }

        let mut best = -INF;
        let mut best_move = None;
        //A timeout leaves `seen` dirty, but it also abandons the whole search.
        self.seen.insert(h);
        for mv in self.ordered_moves(board, tt_move, Some(ply)) {
            let (child, next) = self.child(board, state, mv);
            let first = best_move.is_none();
            let score =
                self.search_child(&child, &next, depth - 1, alpha, beta, first, ply + 1)?;
            if score > best {
                best = score;
                best_move = Some(mv);
                alpha = alpha.max(best);
            }
            if alpha >= beta {
                if !is_noisy(board, mv) {
                    if ply < MAX_PLY && self.killers[ply][0] != Some(mv) {
                        self.killers[ply] = [Some(mv), self.killers[ply][0]];
                    }
                    *self.history_slot(board, mv) += depth as u64 * depth as u64;
                }
                break;
            }
        }
        self.seen.remove(&h);

        if self.use_tt {
            let bound = if best <= alpha_orig {
                Bound::Upper
            } else if best >= beta {
                Bound::Lower
            } else {
                Bound::Exact
            };
            //depth-preferred replacement
            if self.tt.get(h).map_or(true, |prev| prev.depth <= depth) {
                let value = tt_store_score(best, ply);
                self.tt.store(h, Entry { depth, value, bound, mv: best_move });
            }
        }
        Ok(best)
    }

    //Every root move at a fixed depth; `moves` must not be empty.
    fn search_root(
        &mut self, board: &Board, state: &E::State, depth: u32, pv: Option<Move>,
    ) -> Result<(Move, i32), Timeout> {
        let (mut alpha, beta) = (-INF, INF);
        let moves = self.ordered_moves(board, pv, Some(0));
        let mut best_move = moves[0];
        let mut best_score = -INF;
        let h = board.hash();
        let added = self.seen.insert(h);
        for (i, mv) in moves.into_iter().enumerate() {
            let (child, next) = self.child(board, state, mv);
            let score = self.search_child(&child, &next, depth - 1, alpha, beta, i == 0, 1)?;
            if score > best_score {
                best_score = score;
                best_move = mv;
                alpha = alpha.max(best_score);
            }
        }
        if added {
            self.seen.remove(&h);
        }
        Ok((best_move, best_score))
    }

    //Full-window value of one position, for the parity tests.
    pub fn value(&mut self, board: &Board, depth: u32) -> i32 {
        let state = self.eval.root(board);
        //no deadline, so it cannot time out
        self.negamax(board, &state, depth, -INF, INF, 0).unwrap_or(0)
    }
}

pub struct SearchResult {
    pub best_uci: String,
    pub score: i32,     //of the last completed depth
    pub nodes: u64,
    pub depth: u32,     //deepest completed
}

//A completed depth, for reporting.
pub struct Iteration {
    pub depth: u32,
    pub score: i32,
    pub nodes: u64,
    pub pv: Vec<String>,
}

//Iterative deepening within the budget, mirroring the Python bestMoves. `game`
//is the hashes of the positions preceding `board`; `report` hears of each
//completed depth.
pub fn best_move<E: Evaluator>(
    eval: &E, board: &Board, game: &[u64], max_depth: u32, movetime_s: f64, pvs: bool,
    mut report: Option<&mut dyn FnMut(Iteration)>,
) -> SearchResult {
    let legal = uci::legal_moves(board);
    let mut result = SearchResult { best_uci: "0000".to_string(), score: 0, nodes: 0, depth: 0 };
    if legal.is_empty() {
        return result;
    }

    let mut search = Search::new(eval, game, true, true, pvs, TT_LIMIT);
    //An infinite (or unrepresentably long) budget means no deadline.
    search.deadline = Duration::try_from_secs_f64(movetime_s.max(0.0))
        .ok()
        .and_then(|d| Instant::now().checked_add(d));
    let state = eval.root(board);
    let mut best = legal[0];
    let mut pv = None;
    let base_seen = search.seen.clone();

    for d in 1..=max_depth {
        search.seen.clone_from(&base_seen);
        let Ok((mv, score)) = search.search_root(board, &state, d, pv) else {
            break; //discard the incomplete depth, keep last best
        };
        best = mv;
        pv = Some(mv);
        result.score = score;
        result.depth = d;
        if let Some(report) = report.as_mut() {
            let pv = search.principal_variation(board, mv, d);
            report(Iteration { depth: d, score, nodes: search.nodes, pv });
        }
        if score.abs() >= MATE_THRESHOLD || search.check_time().is_err() {
            break;
        }
    }

    result.best_uci = uci::to_uci(board, best);
    result.nodes = search.nodes;
    result
}
