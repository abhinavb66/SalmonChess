//Positions from DeepSalmon's own searches, still without values: label/ gives them
//Stockfish's. Games hardly ever contain the lopsided positions a search visits all the
//time, and a network that hasn't seen them plays far worse than its error on games
//suggests.

use std::cell::RefCell;
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use cozy_chess::{Board, Move};

use crate::ab::Evaluator;
use crate::data::{find_move, Position, Rng, Writer, UNKNOWN};
use crate::deep::{see_ge, Engine};
use crate::uci;
use crate::valuenet::ValueNet;
use crate::weights;

const DEPTH: u32 = 7;           //of DeepSalmon's searches
const SAMPLE: u64 = 4;          //one evaluated position in this many is kept
const DECIDED: i32 = 1500;

//The network, noting some of the positions it is asked about.
struct Sampler<'a> {
    net: &'a ValueNet,
    noted: RefCell<(Rng, Vec<Board>)>,
}

impl Evaluator for Sampler<'_> {
    type State = <ValueNet as Evaluator>::State;

    fn root(&self, board: &Board) -> Self::State {
        self.net.root(board)
    }

    fn child(&self, state: &Self::State, before: &Board, mv: Move, after: &Board) -> Self::State {
        self.net.child(state, before, mv, after)
    }

    fn eval(&self, state: &Self::State, board: &Board) -> i32 {
        let (rng, boards) = &mut *self.noted.borrow_mut();
        if rng.below(SAMPLE) == 0 {
            boards.push(board.clone());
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

//Plays one game against itself from a random opening.
fn play(sampler: &Sampler, rng: &mut Rng) {
    let (mut board, mut history) = (Board::default(), Vec::new());
    let mut engine = Engine::new(4, true);
    let mut decided = 0;
    let random = 6 + rng.below(5);
    for ply in 0..250 {
        let legal = uci::legal_moves(&board);
        let seen = history.iter().filter(|&&h| h == board.hash()).count();
        if legal.is_empty() || uci::terminal_result(&board).is_some() || seen >= 2 || decided > 6 {
            return;
        }
        let mv = if ply < random {
            legal[rng.below(legal.len() as u64) as usize]
        } else {
            let found = engine.best_move(sampler, &board, &history, DEPTH, 0.02, None);
            decided = if found.score.abs() > DECIDED { decided + 1 } else { 0 };
            find_move(&board, &found.best_uci).unwrap()
        };
        history.push(board.hash());
        board.play_unchecked(mv);
    }
}

pub fn collect(out: &str, weights: &str, minutes: f64) {
    let net = weights::read(weights);
    let writer = Writer::create(out);
    let (games, kept) = (AtomicU64::new(0), AtomicU64::new(0));
    let end = Instant::now() + Duration::from_secs_f64(60.0 * minutes);
    let seed = SystemTime::UNIX_EPOCH.elapsed().unwrap().as_nanos() as u64;
    thread::scope(|s| {
        for i in 0..thread::available_parallelism().unwrap().get() as u64 {
            let (net, writer, games, kept) = (&net, &writer, &games, &kept);
            s.spawn(move || {
                let mut rng = Rng(seed ^ (i << 56));
                let mut pen = writer.pen(rng.below(u64::MAX));
                let noted = RefCell::new((Rng(rng.below(u64::MAX)), Vec::new()));
                let sampler = Sampler { net, noted };
                let mut done = HashSet::new();
                while Instant::now() < end {
                    play(&sampler, &mut rng);
                    let boards = std::mem::take(&mut sampler.noted.borrow_mut().1);
                    let mut new = 0;
                    for board in boards {
                        //Checks are searched on, not evaluated.
                        if board.checkers().is_empty() && !wins_something(&board)
                            && done.insert(board.hash())
                        {
                            pen.write(Position::from_board(&board, 0, UNKNOWN));
                            new += 1;
                        }
                    }
                    let total = kept.fetch_add(new, Relaxed) + new;
                    let games = games.fetch_add(1, Relaxed) + 1;
                    if games % 2000 == 0 {
                        println!("{games} games, {total} positions");
                    }
                }
            });
        }
    });
    println!("{} games, {} positions", games.into_inner(), kept.into_inner());
    //label/ shuffles them
}
