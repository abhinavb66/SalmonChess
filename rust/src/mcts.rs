//PUCT MCTS, a faithful transcription of nnue/mcts.py (post visit-fix). Uses an
//index-based arena so the recursive `simulate` never holds a node borrow across
//the recursive call. It makes the same decisions as the Python search but stores
//less: most nodes are visited once, so a node gets its children only on its
//second visit and keeps its board/accumulator only once it is well visited.

use std::collections::HashSet;
use std::hash::{BuildHasherDefault, Hasher};
use std::time::{Duration, Instant};

use cozy_chess::{Board, Move};

//The `seen` keys are already zobrist hashes; the default SipHash is wasted work
//on them. A cheap multiplicative mix spreads the bits well enough for a set
//that holds at most one search path.
#[derive(Default)]
pub(crate) struct U64Hasher(u64);
impl Hasher for U64Hasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("only u64 keys")
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = n.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}
pub(crate) type SeenSet = HashSet<u64, BuildHasherDefault<U64Hasher>>;

use crate::net::{Accumulator, Net};
use crate::uci::{self, Terminal};

const CPUCT: f64 = 1.5;
const FPU_REDUCTION: f64 = 0.3;

//Visits before a node keeps its state (~2KB) instead of having it recomputed
//from its parent's on each visit. About a tenth of the nodes get there.
const KEEP_STATE_VISITS: u32 = 8;
//When a tree reaches this many nodes (40 bytes each), it is pruned to its
//well-visited part, so that a long think can't fill the memory: at most about
//1.4GB with the kept states.
pub const MAX_NODES: usize = 20_000_000;
const PRUNE_KEEP_VISITS: u32 = 8;
//mcts.REPORT_SECONDS
const REPORT_EVERY: Duration = Duration::from_millis(200);

//How a search stands, for reporting.
pub struct Progress {
    pub sims: u64,
    pub pv: Vec<String>,
    //(move, percent of the root's visits, q, mates at once), most visited first
    pub candidates: Vec<(String, f64, f64, bool)>,
}

struct NodeState {
    board: Board,
    acc: Accumulator,
}

impl NodeState {
    fn child(&self, net: &Net, mv: Move) -> NodeState {
        let mut board = self.board.clone();
        board.play_unchecked(mv);
        let acc = self.acc.play(net, &self.board, mv, &board);
        NodeState { board, acc }
    }
}

struct Node {
    prior: f64,
    value_sum: f64,
    state: Option<Box<NodeState>>,
    visits: u32,
    first_child: u32,  // arena index
    child_count: u8,   // 0 = children not attached; no position has over 218 moves
    mv: Option<Move>,
    terminal: Option<Terminal>,
    evaluated: bool,   // the net has valued it, so the next visit attaches children
}

impl Node {
    fn stub(mv: Option<Move>, prior: f64) -> Node {
        Node {
            prior, value_sum: 0.0, state: None, visits: 0, first_child: 0, child_count: 0, mv,
            terminal: None, evaluated: false,
        }
    }
    //(arena start, count)
    fn children(&self) -> Option<(usize, usize)> {
        (self.child_count > 0).then_some((self.first_child as usize, self.child_count as usize))
    }
    fn q(&self) -> f64 {
        if self.visits > 0 {
            self.value_sum / self.visits as f64
        } else {
            0.0
        }
    }
}

struct Tree {
    arena: Vec<Node>,
}

//Retention policy for the between-move subtree. The PUCT head start lives in
//visit counts, so relocate keeps a node's children block only if the node has
//MIN_KEEP_VISITS — a barely-visited node re-expands on its next visit for one
//net eval, same as cold, while its own visits/value_sum are always retained.
//REUSE_MAX_NODES is a hard backstop (40 bytes/node once states are stripped:
//1M nodes ~ 40MB): past it, further blocks are truncated the same way. Reuse
//must be a head start, never a memory liability (an unbounded cache once grew
//until a gauntlet engine stopped answering within the move budget).
const MIN_KEEP_VISITS: u32 = 4;
const REUSE_MAX_NODES: usize = 1_000_000;

//Search tree kept alive between moves for reuse: the cached tree's root is
//the child whose move we returned (its stats/subtree intact, states stripped),
//and `board` is the position after that move. If the next search's position
//matches one of the root's children (i.e. the opponent replied), that subtree
//is promoted to the new root instead of starting cold.
pub struct TreeCache {
    tree: Tree,
    board: Board,
}

impl TreeCache {
    //Test/debug hook: (arena length, root visits) of the cached tree. After a
    //search that promoted a subtree, the cached root (the child we played)
    //keeps visits from previous moves — far more than that call's simulations
    //alone could give it, which is what proves reuse happened.
    pub fn stats(&self) -> (usize, u32) {
        (self.tree.arena.len(), self.tree.arena[0].visits)
    }
    //Test hook: (visits, children, evaluated) per node.
    pub fn nodes(&self) -> Vec<(u32, u8, bool)> {
        self.tree.arena.iter().map(|n| (n.visits, n.child_count, n.evaluated)).collect()
    }
}

//Move the subtree rooted at `root` into a fresh arena, applying a retention
//policy (between moves, or when a search's tree is full): every relocated node's state is dropped (~2KB each, recomputed on the
//next search exactly as in a cold tree), and a node's children block is
//dropped — so it is evaluated afresh on visit — unless the node has `min_visits`
//and the arena is under `max_nodes`. The root's block is always kept: it is
//what try_promote matches the opponent's reply against. Old blocks are
//disjoint and each reachable node is visited once, so a single forward pass
//relocates every kept block.
fn relocate(mut old: Vec<Node>, root: usize, min_visits: u32, max_nodes: usize) -> Tree {
    let mut arena = Vec::with_capacity(1024);
    arena.push(std::mem::replace(&mut old[root], Node::stub(None, 0.0)));
    let mut i = 0;
    while i < arena.len() {
        let (os, cnt) = arena[i].children().unwrap_or((0, 0));
        let keep = i == 0
            || (arena[i].visits >= min_visits && arena.len() + cnt <= max_nodes);
        if keep {
            arena[i].first_child = arena.len() as u32;
            for j in 0..cnt {
                arena.push(std::mem::replace(&mut old[os + j], Node::stub(None, 0.0)));
            }
        } else {
            arena[i].child_count = 0;
            arena[i].evaluated = false;
        }
        arena[i].state = None;
        i += 1;
    }
    Tree { arena }
}

//Promote the cached subtree matching `board` (one opponent reply after our
//played move), if any. The cached root's children enumerate every legal
//reply, so a legal continuation always has a candidate; anything else (new
//game, analysis jump) misses and the caller starts a fresh tree.
fn try_promote(cache: TreeCache, board: &Board) -> Option<Tree> {
    let (cs, cl) = cache.tree.arena[0].children()?;
    let mut found = None;
    for ci in 0..cl {
        let mv = cache.tree.arena[cs + ci].mv.unwrap();
        let mut b = cache.board.clone();
        b.play_unchecked(mv);
        if b.hash() == board.hash() && b.same_position(board) {
            found = Some(cs + ci);
            break;
        }
    }
    Some(relocate(cache.tree.arena, found?, MIN_KEEP_VISITS, REUSE_MAX_NODES))
}

fn terminal_value(t: Terminal) -> f64 {
    match t {
        Terminal::Loss => -1.0,
        Terminal::Draw => 0.0,
    }
}

//Attach child stubs with blended priors. Together with the leaf's value this is
//mcts._expand, put off until the node is visited again.
fn attach_children(tree: &mut Tree, idx: usize, state: &NodeState, net: &Net) {
    let x = net.concat(&state.acc, state.board.side_to_move());
    let moves = uci::legal_moves(&state.board);
    let priors = net.move_priors(&state.board, &moves, &x);
    tree.arena[idx].first_child = tree.arena.len() as u32;
    tree.arena[idx].child_count = moves.len() as u8;
    tree.arena.extend(moves.iter().zip(priors).map(|(&m, p)| Node::stub(Some(m), p)));
}

//One simulation from node `idx`, whose position is `state`, returning its value
//in [-1,1] from the side to move's perspective. `seen` holds the position hashes
//on the path from the root (plus game history).
fn simulate(tree: &mut Tree, idx: usize, state: &NodeState, net: &Net, seen: &mut SeenSet) -> f64 {
    if let Some(t) = tree.arena[idx].terminal {
        return terminal_value(t);
    }
    if !tree.arena[idx].evaluated {
        if let Some(t) = uci::terminal_result(&state.board) {
            tree.arena[idx].terminal = Some(t);
            return terminal_value(t);
        }
        tree.arena[idx].evaluated = true;
        let (value, _) = net.value_and_x(&state.acc, state.board.side_to_move());
        return 2.0 * value - 1.0;
    }
    if tree.arena[idx].child_count == 0 {
        attach_children(tree, idx, state, net);
    }

    //Select the child maximizing PUCT (first max on ties, strict >).
    let (cs, cl) = tree.arena[idx].children().unwrap();
    let sqrt_visits = ((tree.arena[idx].visits + 1) as f64).sqrt();
    let fpu = (tree.arena[idx].q() - FPU_REDUCTION).max(-1.0);
    let mut best = cs;
    let mut best_score = f64::NEG_INFINITY;
    for ci in 0..cl {
        let c = &tree.arena[cs + ci];
        let q = if c.visits > 0 { c.q() } else { fpu };
        let score = q + CPUCT * c.prior * sqrt_visits / (1.0 + c.visits as f64);
        if score > best_score {
            best_score = score;
            best = cs + ci;
        }
    }

    //Out of the arena for the recursion, which needs the arena mutably.
    let child = tree.arena[best].state.take().unwrap_or_else(|| {
        Box::new(state.child(net, tree.arena[best].mv.unwrap()))
    });
    let h = child.board.hash();
    let v_child = if seen.contains(&h) {
        0.0 //repetition on the path -> draw
    } else {
        seen.insert(h);
        let v = simulate(tree, best, &child, net, seen);
        seen.remove(&h);
        v
    };

    let v = -v_child;
    let node = &mut tree.arena[best];
    node.visits += 1;
    node.value_sum += v;
    if node.visits >= KEEP_STATE_VISITS {
        node.state = Some(child);
    }
    v
}

//History positions count as draws only once seen twice (a real threefold), as
//in common.repeated_positions.
pub(crate) fn repeated_positions(history: &[u64]) -> SeenSet {
    let mut once: SeenSet = SeenSet::default();
    let mut twice: SeenSet = SeenSet::default();
    for &h in history {
        if !once.insert(h) {
            twice.insert(h);
        }
    }
    twice
}

//Best child first by (visits, q); equals keep their order, as Python's sort does.
fn ranked(tree: &Tree, idx: usize) -> Vec<usize> {
    let (cs, cl) = tree.arena[idx].children().unwrap_or((0, 0));
    let mut order: Vec<usize> = (cs..cs + cl).collect();
    order.sort_by(|&a, &b| {
        let (a, b) = (&tree.arena[a], &tree.arena[b]);
        b.visits.cmp(&a.visits).then(b.q().total_cmp(&a.q()))
    });
    order
}

//mcts._report. It only reads the tree; None before any root move has a visit.
fn progress(tree: &Tree, board: &Board, sims: u64) -> Option<Progress> {
    let root = ranked(tree, 0);
    let total: u64 = root.iter().map(|&i| tree.arena[i].visits as u64).sum();
    if total == 0 {
        return None;
    }
    let candidates = root
        .iter()
        .take(5)
        .map(|&i| &tree.arena[i])
        .filter(|c| c.visits > 0)
        .map(|c| {
            let percent = 100.0 * c.visits as f64 / total as f64;
            let mates = c.terminal == Some(Terminal::Loss);
            (uci::to_uci(board, c.mv.unwrap()), percent, c.q(), mates)
        })
        .collect();
    let mut pv = Vec::new();
    let (mut idx, mut board) = (0, board.clone());
    while let Some(&best) = ranked(tree, idx).first() {
        if tree.arena[best].visits == 0 {
            break;
        }
        let mv = tree.arena[best].mv.unwrap();
        pv.push(uci::to_uci(&board, mv));
        board.play_unchecked(mv);
        idx = best;
    }
    Some(Progress { sims, pv, candidates })
}

//Build (or adopt) the root and run simulations until the cap or deadline,
//pruning the tree whenever it reaches `max_nodes`. Returns the tree (root at index 0, with children after
//>=2 simulations) and the number of simulations run in THIS call (a promoted
//root keeps old visits).
fn run(
    net: &Net, board: &Board, history: &[u64], deadline: Option<Instant>, cap: u64,
    max_nodes: usize, promoted: Option<Tree>, report: &mut Option<&mut dyn FnMut(Progress)>,
) -> (Tree, u64) {
    let mut tree = promoted.unwrap_or_else(|| {
        let mut t = Tree { arena: Vec::with_capacity(1024) };
        t.arena.push(Node::stub(None, 1.0));
        t
    });
    let root = NodeState { board: board.clone(), acc: Accumulator::from_board(net, board) };

    let mut seen = repeated_positions(history);
    seen.insert(board.hash());

    let mut sims: u64 = 0;
    let mut next_report = Instant::now() + REPORT_EVERY;
    loop {
        simulate(&mut tree, 0, &root, net, &mut seen);
        tree.arena[0].visits += 1; //the root's own visit (see bestMove in mcts.py)
        sims += 1;
        if let Some(report) = report.as_mut() {
            if sims % 16 == 0 && Instant::now() >= next_report {
                if let Some(p) = progress(&tree, board, sims) {
                    report(p);
                }
                next_report = Instant::now() + REPORT_EVERY;
            }
        }
        if sims >= cap {
            break;
        }
        if tree.arena.len() >= max_nodes {
            tree = relocate(tree.arena, 0, PRUNE_KEEP_VISITS, max_nodes / 2);
        }
        if let Some(d) = deadline {
            if Instant::now() >= d {
                break;
            }
        }
    }
    (tree, sims)
}

fn deadline_for(movetime_s: f64) -> Option<Instant> {
    if movetime_s.is_finite() {
        Some(Instant::now() + Duration::from_secs_f64(movetime_s.max(0.0)))
    } else {
        None
    }
}

pub struct SearchResult {
    pub best_uci: String,
    pub sims: u64,
}

//Best move by MCTS within the budget, mirroring mcts.bestMove. `cache` (when
//tree reuse is enabled) carries the previous move's tree in and this move's
//tree out; pass a `&mut None` throwaway to search statelessly.
pub fn search(
    net: &Net, fen: &str, history: &[u64], movetime_s: f64, max_sims: Option<u64>,
    cache: &mut Option<TreeCache>, reuse: bool, mut report: Option<&mut dyn FnMut(Progress)>,
) -> Result<SearchResult, String> {
    let board = Board::from_fen(fen, false).map_err(|e| format!("bad fen: {:?}", e))?;
    //Taken unconditionally: a stale tree from an unrelated position would just
    //miss in try_promote, and holding it across early returns wastes memory.
    let promoted = cache.take().filter(|_| reuse).and_then(|c| try_promote(c, &board));

    let moves = uci::legal_moves(&board);
    if moves.is_empty() {
        return Ok(SearchResult { best_uci: "0000".to_string(), sims: 0 });
    }
    if moves.len() == 1 {
        return Ok(SearchResult { best_uci: uci::to_uci(&board, moves[0]), sims: 0 });
    }

    let cap = max_sims.unwrap_or(u64::MAX);
    let (tree, sims) = run(
        net, &board, history, deadline_for(movetime_s), cap, MAX_NODES, promoted, &mut report,
    );
    if let Some(report) = report.as_mut() {
        if let Some(p) = progress(&tree, &board, sims) {
            report(p);
        }
    }

    let (cs, cl) = match tree.arena[0].children() {
        Some(c) => c,
        None => return Ok(SearchResult { best_uci: uci::to_uci(&board, moves[0]), sims }),
    };
    //Best root move by (visits, q), first max on ties (matches Python's max()).
    let mut best = cs;
    let mut best_key = (0u32, f64::NEG_INFINITY);
    for ci in 0..cl {
        let c = &tree.arena[cs + ci];
        let key = (c.visits, c.q());
        if key.0 > best_key.0 || (key.0 == best_key.0 && key.1 > best_key.1) {
            best_key = key;
            best = cs + ci;
        }
    }
    let mv = tree.arena[best].mv.unwrap();
    let best_uci = uci::to_uci(&board, mv);
    if reuse {
        //Cache only the played child's subtree (stripped, truncated) — the
        //rest of the tree is dead the moment we commit to this move.
        let t = relocate(tree.arena, best, MIN_KEEP_VISITS, REUSE_MAX_NODES);
        let mut after = board.clone();
        after.play_unchecked(mv);
        *cache = Some(TreeCache { tree: t, board: after });
    }
    Ok(SearchResult { best_uci, sims })
}

//(simulations, nodes, stored states) of a cold search, for the memory tests.
pub fn tree_size(
    net: &Net, fen: &str, sims: u64, max_nodes: usize,
) -> Result<(u64, usize, usize), String> {
    let board = Board::from_fen(fen, false).map_err(|e| format!("bad fen: {:?}", e))?;
    let (tree, sims) = run(net, &board, &[], None, sims, max_nodes, None, &mut None);
    let states = tree.arena.iter().filter(|n| n.state.is_some()).count();
    Ok((sims, tree.arena.len(), states))
}

//Root children (uci, visits, value_sum) after `sims` simulations, for the tests
//and the benchmark's signature. None at all means the position is terminal.
pub fn root_child_stats(
    net: &Net, fen: &str, history: &[u64], sims: u64, max_nodes: usize,
) -> Result<Vec<(String, u32, f64)>, String> {
    let board = Board::from_fen(fen, false).map_err(|e| format!("bad fen: {:?}", e))?;
    let (mut tree, _) = run(net, &board, history, None, sims, max_nodes, None, &mut None);
    if tree.arena[0].evaluated && tree.arena[0].child_count == 0 {
        let acc = Accumulator::from_board(net, &board);
        attach_children(&mut tree, 0, &NodeState { board: board.clone(), acc }, net);
    }
    let (cs, cl) = match tree.arena[0].children() {
        Some(c) => c,
        None => return Ok(vec![]),
    };
    Ok((0..cl)
        .map(|ci| {
            let c = &tree.arena[cs + ci];
            (uci::to_uci(&board, c.mv.unwrap()), c.visits, c.value_sum)
        })
        .collect())
}
