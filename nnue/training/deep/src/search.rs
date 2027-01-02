//Positions from DeepSalmon's own searches, still without values: label/ gives them
//Stockfish's. Games hardly ever contain the lopsided positions a search visits all the
//time, and a network that hasn't seen them plays far worse than its error on games
//suggests.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use cozy_chess::{Board, Move};

use crate::ab::Evaluator;
use crate::data::{Position, Positions, Rng, Writer, UNKNOWN};
use crate::deep::{see_ge, Engine};
use crate::uci;
use crate::valuenet::ValueNet;
use crate::weights;

//How deep DeepSalmon searches, and how many of the positions it evaluates are noted
pub struct Kind {
    depth: u64,
    depths: u64,                //each search is up to this many - 1 deeper
    kept: usize,
}

pub const NORMAL: Kind = Kind { depth: 4, depths: 3, kept: 64 };
//Of four times as many searches in the same time
pub const SHALLOW: Kind = Kind { depth: 1, depths: 4, kept: 8 };

const RUN: usize = 1024;        //starting positions read at once, which spares the disk

//The positions noted so far of a search, each evaluated one as likely as any other.
struct Noted {
    rng: Rng,
    kept: usize,
    seen: u64,
    boards: Vec<Board>,
}

//The network, noting some of the positions it is asked about.
struct Sampler<'a> {
    net: &'a ValueNet,
    noted: RefCell<Noted>,
}

impl Evaluator for Sampler<'_> {
    type State = <ValueNet as Evaluator>::State;

    fn root(&self, board: &Board) -> Self::State {
        self.net.root(board)
    }

    fn child(&self, state: &Self::State, before: &Board, mv: Move, after: &Board) -> Self::State {
        self.net.child(state, before, mv, after)
    }

    fn advance(
        &self, state: &Self::State, before: &Board, mv: Move, after: &Board, to: &mut Self::State,
    ) {
        self.net.advance(state, before, mv, after, to)
    }

    fn eval(&self, state: &Self::State, board: &Board) -> i32 {
        let noted = &mut *self.noted.borrow_mut();
        noted.seen += 1;
        if noted.boards.len() < noted.kept {
            noted.boards.push(board.clone());
        } else {
            let i = noted.rng.below(noted.seen) as usize;
            if i < noted.kept {
                noted.boards[i] = board.clone();
            }
        }
        self.net.eval(state, board)
    }
}

//Would a capture or promotion win something? The search looks at those before it trusts
//an evaluation, so label/ would leave most of these positions out. This is cheaper.
fn wins_something(board: &Board) -> bool {
    uci::legal_moves(board).into_iter().any(|mv| {
        let capture = uci::is_capture(board, mv) && !uci::is_castling(board, mv);
        (capture || mv.promotion.is_some()) && see_ge(board, mv, 1)
    })
}

//Searches from random positions of the folders `roots`. Those have to be of very many
//games: a network learned the searches of 24,500 games by heart, and got worse elsewhere.
pub fn collect(kind: Kind, out: &str, weights: &str, minutes: f64, roots: &[&str]) {
    let net = weights::read(weights);
    let roots: Vec<_> = roots.iter().map(|dir| Positions::open(dir)).collect();
    let writer = Writer::create(out);
    let (searches, kept) = (AtomicU64::new(0), AtomicU64::new(0));
    let end = Instant::now() + Duration::from_secs_f64(60.0 * minutes);
    let seed = SystemTime::UNIX_EPOCH.elapsed().unwrap().as_nanos() as u64;
    thread::scope(|s| {
        for i in 0..thread::available_parallelism().unwrap().get() as u64 {
            let (net, roots, writer, searches, kept) = (&net, &roots, &writer, &searches, &kept);
            let kind = &kind;
            s.spawn(move || {
                let mut rng = Rng(seed ^ (i << 56));
                let mut pen = writer.pen(rng.below(u64::MAX));
                let noted = Noted {
                    rng: Rng(rng.below(u64::MAX)), kept: kind.kept, seen: 0, boards: Vec::new(),
                };
                let sampler = Sampler { net, noted: RefCell::new(noted) };
                let mut engine = Engine::new(1, true);
                let mut run = [].iter();
                while Instant::now() < end {
                    let Some(root) = run.next() else {
                        let from = &roots[rng.below(roots.len() as u64) as usize];
                        run = from.slice(rng.below(from.len() as u64) as usize, RUN).iter();
                        continue;
                    };
                    let Some(board) = root.board() else { continue };
                    let depth = kind.depth + rng.below(kind.depths);
                    engine.best_move(&sampler, &board, &[], depth as u32, 1.0, None);

                    let noted = &mut *sampler.noted.borrow_mut();
                    noted.seen = 0;
                    noted.boards.sort_unstable_by_key(|board| board.hash());
                    noted.boards.dedup();
                    let mut new = 0;
                    for board in noted.boards.drain(..) {
                        //Checks are searched on, not evaluated.
                        if board.checkers().is_empty() && !wins_something(&board) {
                            pen.write(Position::from_board(&board, 0, UNKNOWN));
                            new += 1;
                        }
                    }
                    let total = kept.fetch_add(new, Relaxed) + new;
                    let searches = searches.fetch_add(1, Relaxed) + 1;
                    if searches % 1_000_000 == 0 {
                        println!("{searches} searches, {total} positions");
                    }
                }
            });
        }
    });
    println!("{} searches, {} positions", searches.into_inner(), kept.into_inner());
    //label/ shuffles them
}
