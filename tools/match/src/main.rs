//Plays two versions of DeepSalmon against each other: see run.sh.

use std::sync::Mutex;
use std::thread;
use std::time::SystemTime;

use cozy_chess::{Board, Color, Move};

const WIN: i32 = 900;           //both sides agree on this for WIN_PLIES: a win
const WIN_PLIES: u32 = 6;
const DRAW: i32 = 8;            //or on less than this for DRAW_PLIES: a draw
const DRAW_PLIES: u32 = 16;
const DRAW_FROM: usize = 80;

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) % n as u64) as usize
    }
}

fn legal(board: &Board) -> Vec<Move> {
    let mut moves = Vec::new();
    board.generate_moves(|set| {
        moves.extend(set);
        false
    });
    moves
}

//Eight or nine plies, each a random one of the moves that a short search finds nearly as
//good as the best, or of all with MATCH_OPENINGS=random. Networks can differ a lot in how
//well they know positions that no sensible game reaches. Afterwards one side is a little
//better: each opening is played with both colours, so an edge makes games decisive, not
//unfair.
fn opening(rng: &mut Rng, net: &old::Net) -> (Board, Vec<u64>) {
    const NEARLY: i32 = 40;             //centipawns
    let any = std::env::var("MATCH_OPENINGS").is_ok_and(|kind| kind == "random");
    loop {
        let (mut board, mut history) = (Board::default(), Vec::new());
        let mut judge = old::Side::new(net);
        for _ in 0..8 + rng.below(2) {
            let mut moves: Vec<(Move, i32)> = legal(&board).into_iter().map(|mv| (mv, 0)).collect();
            if !any {
                for (mv, score) in &mut moves {
                    let mut after = board.clone();
                    after.play_unchecked(*mv);
                    *score = match old::finished(&after) {
                        Some(mate) => if mate { 900_000 } else { 0 },
                        None => -judge.play(&after, &[], 0.001).1,
                    };
                }
                let best = moves.iter().map(|m| m.1).max().unwrap_or(0);
                moves.retain(|m| m.1 >= best - NEARLY);
            }
            if moves.is_empty() {
                break;
            }
            history.push(board.hash());
            board.play_unchecked(moves[rng.below(moves.len())].0);
        }
        if old::finished(&board).is_none() {
            let score = judge.play(&board, &history, 0.02).1.abs();
            if (20..=130).contains(&score) {
                return (board, history);
            }
        }
    }
}

#[derive(Default, Clone)]
struct Work {
    nodes: [u64; 2],
    depth: [u64; 2],
    moves: [u64; 2],
}

//Twice the new version's score: 0, 1 or 2.
fn game(
    start: &(Board, Vec<u64>), new_side: Color, old: &mut old::Side, new: &mut new::Side,
    seconds: f64, work: &mut Work,
) -> usize {
    let (mut board, mut history) = start.clone();
    let (mut winning, mut drawish) = (0i32, 0);
    loop {
        let side = board.side_to_move();
        let seen = history.iter().filter(|&&h| h == board.hash()).count();
        match old::finished(&board) {
            Some(true) => return if side == new_side { 0 } else { 2 },
            Some(false) => return 1,
            None if seen >= 2 || history.len() > 500 => return 1,
            None => {}
        }
        let is_new = side == new_side;
        let (mv, score, nodes, depth) = if is_new {
            new.play(&board, &history, seconds)
        } else {
            old.play(&board, &history, seconds)
        };
        work.nodes[is_new as usize] += nodes;
        work.depth[is_new as usize] += depth as u64;
        work.moves[is_new as usize] += 1;
        let for_new = if is_new { score } else { -score };
        winning = match for_new {
            s if s >= WIN => winning.max(0) + 1,
            s if s <= -WIN => winning.min(0) - 1,
            _ => 0,
        };
        drawish = if score.abs() <= DRAW { drawish + 1 } else { 0 };
        if winning.unsigned_abs() >= WIN_PLIES {
            return if winning > 0 { 2 } else { 0 };
        }
        if drawish >= DRAW_PLIES && history.len() >= DRAW_FROM {
            return 1;
        }
        history.push(board.hash());
        board.play_unchecked(mv);
    }
}

fn elo(score: f64) -> f64 {
    let score = score.clamp(1e-3, 1.0 - 1e-3);
    -400.0 * (1.0 / score - 1.0).log10()
}

fn expected(elo: f64) -> f64 {
    1.0 / (1.0 + 10f64.powf(-elo / 400.0))
}

//Pairs by the new version's points in halves, 0 to 4.
struct Tally {
    pairs: [u64; 5],
    games: [u64; 3],
    work: Work,
}

impl Tally {
    fn count(&self) -> f64 {
        self.pairs.iter().sum::<u64>() as f64
    }

    //Mean score of a pair, from 0 to 1, and its variance.
    fn moments(&self) -> (f64, f64) {
        let n = self.count();
        let over = |f: &dyn Fn(f64) -> f64| {
            self.pairs.iter().enumerate().map(|(i, &c)| f(i as f64 / 4.0) * c as f64).sum::<f64>() / n
        };
        let mean = over(&|x| x);
        (mean, over(&|x| (x - mean) * (x - mean)).max(1e-4))
    }

    //Log-likelihood ratio of a gain of elo1 against one of elo0.
    fn llr(&self, elo0: f64, elo1: f64) -> f64 {
        let ((mean, variance), s0, s1) = (self.moments(), expected(elo0), expected(elo1));
        self.count() * (s1 - s0) * (2.0 * mean - s0 - s1) / (2.0 * variance)
    }

    fn line(&self, elo0: f64, elo1: f64) -> String {
        let (mean, variance) = self.moments();
        let error = 1.96 * (variance / self.count()).sqrt();
        let [l, d, w] = self.games;
        let per = |total: [u64; 2]| [0, 1].map(|i| total[i] as f64 / self.work.moves[i] as f64);
        let (nodes, depth) = (per(self.work.nodes), per(self.work.depth));
        format!(
            "{} games: +{w} ={d} -{l}  Elo {:+.0} ({:+.0} to {:+.0})  LLR {:.2}  nodes {:.0}/{:.0}  depth {:.1}/{:.1}",
            w + d + l, elo(mean), elo(mean - error), elo(mean + error), self.llr(elo0, elo1),
            nodes[0], nodes[1], depth[0], depth[1],
        )
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let number = |i: usize, default: f64| args.get(i).map_or(default, |a| a.parse().unwrap());
    if args.len() < 4 {
        eprintln!("usage: match <old weights> <new weights> <ms> <max games> [elo0 0] [elo1 10]");
        std::process::exit(2);
    }
    let (old_net, new_net) = (old::Net::read(&args[0]), new::Net::read(&args[1]));
    let (seconds, max_pairs) = (number(2, 15.0) / 1000.0, number(3, 1000.0) as u64 / 2);
    let (elo0, elo1) = (number(4, 0.0), number(5, 10.0));
    let bound = 19f64.ln();
    let threads = std::env::var("MATCH_THREADS").ok().map_or_else(
        || thread::available_parallelism().unwrap().get(), |t| t.parse().unwrap());
    let tally = Mutex::new(Tally { pairs: [0; 5], games: [0; 3], work: Work::default() });
    let seed = SystemTime::UNIX_EPOCH.elapsed().unwrap().as_nanos() as u64;
    let over = |t: &Tally| {
        let n = t.count() as u64;
        n >= max_pairs || (n >= 30 && t.llr(elo0, elo1).abs() >= bound)
    };
    thread::scope(|s| {
        for i in 0..threads as u64 {
            let (tally, old_net, new_net, over) = (&tally, &old_net, &new_net, &over);
            s.spawn(move || {
                let mut rng = Rng(seed ^ (i << 56));
                loop {
                    let start = opening(&mut rng, old_net);
                    let mut work = Work::default();
                    let results = [Color::White, Color::Black].map(|new_side| {
                        let (mut old, mut new) = (old::Side::new(old_net), new::Side::new(new_net));
                        game(&start, new_side, &mut old, &mut new, seconds, &mut work)
                    });
                    let mut t = tally.lock().unwrap();
                    if over(&t) {
                        return;
                    }
                    t.pairs[results[0] + results[1]] += 1;
                    for r in results {
                        t.games[r] += 1;
                    }
                    for i in 0..2 {
                        t.work.nodes[i] += work.nodes[i];
                        t.work.depth[i] += work.depth[i];
                        t.work.moves[i] += work.moves[i];
                    }
                    if t.count() as u64 % 100 == 0 && !over(&t) {
                        println!("{}", t.line(elo0, elo1));
                    }
                }
            });
        }
    });
    let t = tally.into_inner().unwrap();
    let llr = t.llr(elo0, elo1);
    let verdict = if llr >= bound { "better" } else if llr <= -bound { "not better" } else { "undecided" };
    println!("DONE {}  {verdict}", t.line(elo0, elo1));
}
