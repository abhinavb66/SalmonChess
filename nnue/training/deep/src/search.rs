//Positions from DeepSalmon's own searches, labelled by a short Stockfish search.
//People's games hardly ever contain the lopsided positions a search visits all the
//time, and a network that hasn't seen them plays far worse than its error on games
//suggests.

use std::cell::RefCell;
use std::collections::HashSet;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use cozy_chess::{Board, Move};

use crate::ab::Evaluator;
use crate::data::{find_move, is_quiet, Writer, SCORE_LIMIT};
use crate::deep::Engine;
use crate::uci;
use crate::valuenet::ValueNet;
use crate::weights;

const DEPTH: u32 = 7;           //of DeepSalmon's searches
const LABEL_DEPTH: u32 = 5;     //of Stockfish's
const SAMPLE: u64 = 45;         //one evaluated position in this many is kept
const DECIDED: i32 = 1500;

struct Rng(u64);

impl Rng {
    //splitmix64
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) % n
    }
}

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

struct Stockfish {
    process: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
}

impl Stockfish {
    fn start() -> Stockfish {
        let path = std::env::var("STOCKFISH_PATH").unwrap_or("/usr/games/stockfish".to_string());
        let mut process = Command::new(&path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap_or_else(|e| panic!("{path}: {e}"));
        let input = process.stdin.take().unwrap();
        let output = BufReader::new(process.stdout.take().unwrap());
        Stockfish { process, input, output }
    }

    //The score for the side to move and the best move.
    fn label(&mut self, board: &Board) -> Option<(i32, Move)> {
        writeln!(self.input, "position fen {board}\ngo depth {LABEL_DEPTH}").unwrap();
        let mut score = None;
        loop {
            let mut line = String::new();
            assert!(self.output.read_line(&mut line).unwrap() > 0, "Stockfish stopped");
            let words: Vec<&str> = line.split_whitespace().collect();
            if words.first() == Some(&"bestmove") {
                return Some((score?, find_move(board, words[1])?));
            }
            if let Some(i) = words.iter().position(|&w| w == "score") {
                let value: i32 = words[i + 2].parse().unwrap();
                score = Some(if words[i + 1] == "cp" { value } else { SCORE_LIMIT * value.signum() });
            }
        }
    }
}

impl Drop for Stockfish {
    fn drop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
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
    let writer = Mutex::new(Writer::create(out));
    let (games, kept) = (AtomicU64::new(0), AtomicU64::new(0));
    let end = Instant::now() + Duration::from_secs_f64(60.0 * minutes);
    let seed = SystemTime::UNIX_EPOCH.elapsed().unwrap().as_nanos() as u64;
    thread::scope(|s| {
        for i in 0..thread::available_parallelism().unwrap().get() as u64 {
            let (net, writer, games, kept) = (&net, &writer, &games, &kept);
            s.spawn(move || {
                let mut rng = Rng(seed ^ (i << 56));
                let noted = RefCell::new((Rng(rng.below(u64::MAX)), Vec::new()));
                let sampler = Sampler { net, noted };
                let (mut stockfish, mut done) = (Stockfish::start(), HashSet::new());
                while Instant::now() < end {
                    play(&sampler, &mut rng);
                    let boards = std::mem::take(&mut sampler.noted.borrow_mut().1);
                    let mut found = Vec::new();
                    for board in boards {
                        if !board.checkers().is_empty() || !done.insert(board.hash()) {
                            continue;
                        }
                        if let Some((score, best)) = stockfish.label(&board) {
                            if is_quiet(&board, best) {
                                found.push((board, score));
                            }
                        }
                    }
                    let total = kept.fetch_add(found.len() as u64, Relaxed) + found.len() as u64;
                    let mut writer = writer.lock().unwrap();
                    for (board, score) in found {
                        writer.write(&board, score);
                    }
                    let games = games.fetch_add(1, Relaxed) + 1;
                    if games % 200 == 0 {
                        println!("{games} games, {total} positions");
                    }
                }
            });
        }
    });
    println!("{} games, {} positions", games.into_inner(), kept.into_inner());
}
