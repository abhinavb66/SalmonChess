//The trainer. Most of the network's input is empty, so loops over per-thread
//gradients are several times faster on a CPU than PyTorch. valuenet.rs describes the
//network; here it is in floating point, with an activation of 1 for every full scale.

use std::thread;
use std::time::Instant;

use crate::kernels::{add, add_times, dot, gather, pair, pair_back};
use crate::data::{Position, Positions, Rng, CERTAIN, MEN, UNKNOWN};
use crate::valuenet::{zone, FIRST, INPUTS, OUTPUTS, SECOND, SUMS, ZONES};
use crate::weights;

const HELD_OUT: usize = 1 << 17;        //of each source's end, for measuring the error
const LAST_RATE: f32 = 1e-5;
//What the integer version can hold: the inputs and the first layer, then the others.
const LARGEST: f32 = 1.98;
const LARGEST_LATER: f32 = 7.99;

const HALF: usize = SUMS / 2;

//Parameters are one array.
const BIAS: usize = INPUTS * SUMS;              //of the sums, after inputs [INPUTS, SUMS]
const W1: usize = BIAS + SUMS;                  //[OUTPUTS, FIRST, SUMS]
const B1: usize = W1 + OUTPUTS * FIRST * SUMS;
const W2: usize = B1 + OUTPUTS * FIRST;         //[OUTPUTS, SECOND, 2 * FIRST]
const B2: usize = W2 + OUTPUTS * SECOND * 2 * FIRST;
const W3: usize = B2 + OUTPUTS * SECOND;        //[OUTPUTS, SECOND]
const B3: usize = W3 + OUTPUTS * SECOND;
pub const PARAMETERS: usize = B3 + OUTPUTS;
pub const LAYOUT: [usize; 8] = [BIAS, W1, B1, W2, B2, W3, B3, PARAMETERS];

pub struct Options<'a> {
    from: Vec<(&'a str, f64)>,  //folders, and the share of samples to take from each
    millions: f64,              //training samples; positions are used repeatedly
    result: f32,                //weight of the game's result in the target
    rate: f32,
    batch: usize,
    start: Option<&'a str>,     //a .floats file to go on from
}

impl<'a> Options<'a> {
    pub fn parse(args: &[&'a str]) -> Options<'a> {
        let mut options =
            Options { from: Vec::new(), millions: 600.0, result: 0.0, rate: 4e-3, batch: 4096, start: None };
        for pair in args.chunks(2) {
            match *pair {
                ["--from", source] => {
                    let (dir, share) = source.rsplit_once(':').unwrap_or((source, "1"));
                    options.from.push((dir, share.parse().expect("share")));
                }
                ["--millions", n] => options.millions = n.parse().expect("--millions"),
                ["--result", x] => options.result = x.parse().expect("--result"),
                ["--rate", x] => options.rate = x.parse().expect("--rate"),
                ["--batch", n] => options.batch = n.parse().expect("--batch"),
                ["--start", path] => options.start = Some(path),
                _ => panic!("unknown option {pair:?}"),
            }
        }
        assert!(!options.from.is_empty(), "--from is needed");
        options
    }
}

fn sum_up(to: &mut [f32], from: &[f32]) {
    to.iter_mut().zip(from).for_each(|(to, from)| *to += from);
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

//The expected result for the side to move that the network should learn.
fn target(p: &Position, result: f32) -> f32 {
    let by_value = 0.5 + 0.5 * p.value as f32 / CERTAIN;
    if p.result == UNKNOWN {
        return by_value;
    }
    (1.0 - result) * by_value + result * (0.5 + 0.5 * p.result as f32)
}

//Both sides' rows in the input weights, as valuenet numbers them: each side sees the
//board from its end, mirrored if its king is on files a-d, with weights for the zone
//its king is in. Returns how many.
fn rows(p: &Position, own: &mut [usize; MEN], other: &mut [usize; MEN]) -> usize {
    let count = p.men(own);
    let king = |kind: usize| own[..count].iter().find(|&&m| m / 64 == kind).map_or(0, |&m| m % 64);
    let mirror = |king: usize| if king % 8 < 4 { 7 } else { 0 };
    let (own_king, other_king) = (king(5), king(11) ^ 56);
    let (own_flip, other_flip) = (mirror(own_king), 56 ^ mirror(other_king));
    let own_zone = 768 * zone(own_king ^ own_flip);
    let other_zone = 768 * zone(other_king ^ mirror(other_king));
    for i in 0..count {
        let man = own[i];
        own[i] = own_zone + (man ^ own_flip);
        other[i] = other_zone + (((man + 384) % 768) ^ other_flip);
    }
    count
}

//The working memory of one pass.
struct Work {
    sums: Vec<f32>,             //both sides'
    pairs: Vec<f32>,
    back_pairs: Vec<f32>,
    back: Vec<f32>,             //of the sums
}

//Adds one position's squared error, and its gradient if asked to.
#[inline(always)]
fn learn(
    p: &[f32], position: &Position, result: f32, work: &mut Work, gradient: Option<&mut [f32]>,
) -> f64 {
    let (mut own, mut other) = ([0; MEN], [0; MEN]);
    let count = rows(position, &mut own, &mut other);
    let (own, other) = (&own[..count], &other[..count]);
    let output = (count - 2) / 4;
    let Work { sums, pairs, back_pairs, back } = work;
    {
        let (a, b) = sums.split_at_mut(SUMS);
        gather(&p[..BIAS], &p[BIAS..W1], own, a);
        gather(&p[..BIAS], &p[BIAS..W1], other, b);
    }
    for (side, pairs) in pairs.chunks_exact_mut(HALF).enumerate() {
        pair(&sums[side * SUMS..][..SUMS], pairs);
    }

    let w1 = &p[W1 + output * FIRST * SUMS..][..FIRST * SUMS];
    let mut h1 = [0f32; FIRST];
    let mut x1 = [0f32; 2 * FIRST];
    for i in 0..FIRST {
        h1[i] = p[B1 + output * FIRST + i] + dot(&w1[i * SUMS..][..SUMS], pairs);
        x1[i] = h1[i].clamp(0.0, 1.0);
        x1[FIRST + i] = (h1[i] * h1[i]).min(1.0);
    }
    let w2 = &p[W2 + output * SECOND * 2 * FIRST..][..SECOND * 2 * FIRST];
    let mut h2 = [0f32; SECOND];
    let mut x2 = [0f32; SECOND];
    for i in 0..SECOND {
        h2[i] = p[B2 + output * SECOND + i] + dot(&w2[i * 2 * FIRST..][..2 * FIRST], &x1);
        x2[i] = h2[i].clamp(0.0, 1.0);
    }
    let w3 = &p[W3 + output * SECOND..][..SECOND];
    let chance = sigmoid(p[B3 + output] + dot(w3, &x2));
    let miss = chance - target(position, result);
    let error = (miss * miss) as f64;

    let Some(g) = gradient else { return error };
    let slope = 2.0 * miss * chance * (1.0 - chance);
    g[B3 + output] += slope;
    add_times(&mut g[W3 + output * SECOND..][..SECOND], slope, &x2);
    let mut back1 = [0f32; 2 * FIRST];
    for i in 0..SECOND {
        if h2[i] > 0.0 && h2[i] < 1.0 {
            let slope = slope * w3[i];
            g[B2 + output * SECOND + i] += slope;
            let at = (output * SECOND + i) * 2 * FIRST;
            add_times(&mut g[W2 + at..][..2 * FIRST], slope, &x1);
            add_times(&mut back1, slope, &w2[i * 2 * FIRST..][..2 * FIRST]);
        }
    }
    back_pairs.fill(0.0);
    for i in 0..FIRST {
        let mut slope = 0.0;
        if h1[i] > 0.0 && h1[i] < 1.0 {
            slope += back1[i];
        }
        if h1[i].abs() < 1.0 {
            slope += back1[FIRST + i] * 2.0 * h1[i];
        }
        if slope != 0.0 {
            g[B1 + output * FIRST + i] += slope;
            add_times(&mut g[W1 + (output * FIRST + i) * SUMS..][..SUMS], slope, pairs);
            add_times(back_pairs, slope, &w1[i * SUMS..][..SUMS]);
        }
    }
    for (side, slopes) in back_pairs.chunks_exact(HALF).enumerate() {
        pair_back(&sums[side * SUMS..][..SUMS], slopes, &mut back[side * SUMS..][..SUMS]);
    }
    for (side, rows) in [own, other].into_iter().enumerate() {
        let back = &back[side * SUMS..][..SUMS];
        add(&mut g[BIAS..W1], back);
        for &row in rows {
            add(&mut g[row * SUMS..][..SUMS], back);
        }
    }
    error
}

//The summed squared error in expected results. Adds up its gradient if asked to.
fn pass(p: &[f32], positions: &[Position], result: f32, mut gradient: Option<&mut [f32]>) -> f64 {
    let zeros = |n| vec![0f32; n];
    let mut work = Work {
        sums: zeros(2 * SUMS), pairs: zeros(SUMS), back_pairs: zeros(SUMS), back: zeros(2 * SUMS),
    };
    positions.iter().map(|x| learn(p, x, result, &mut work, gradient.as_deref_mut())).sum()
}

fn mean_error(p: &[f32], source: &Source, result: f32, threads: usize) -> f64 {
    let total: f64 = thread::scope(|s| {
        let parts: Vec<_> = source.test.chunks(source.test.len().div_ceil(threads))
            .map(|part| s.spawn(move || pass(p, part, result, None)))
            .collect();
        parts.into_iter().map(|t| t.join().unwrap()).sum()
    });
    total / source.test.len() as f64
}

fn initial() -> Vec<f32> {
    let mut rng = Rng(0);
    let mut random = |size: f32| (rng.below(1 << 24) as f32 / (1 << 23) as f32 - 1.0) * size;
    let mut p = vec![0.0; PARAMETERS];
    p[..768 * SUMS].fill_with(|| random(0.08));
    p[BIAS..W1].fill(0.25);
    p[W1..B1].fill_with(|| random(0.05));
    p[W2..B2].fill_with(|| random(0.25));
    p[B2..W3].fill_with(|| random(0.1));
    p[W3..B3].fill_with(|| random(0.25));
    //every zone starts out the same
    for zone in 1..ZONES {
        p.copy_within(..768 * SUMS, zone * 768 * SUMS);
    }
    p
}

//Parameters saved by an earlier run, also one with a single king zone.
fn read(path: &str) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let floats: Vec<f32> =
        bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    if floats.len() == PARAMETERS {
        return floats;
    }
    let one_zone = 768 * SUMS;
    assert_eq!(floats.len(), PARAMETERS - (ZONES - 1) * one_zone, "{path} has another shape");
    let mut p: Vec<f32> = floats[..one_zone].repeat(ZONES);
    p.extend(&floats[one_zone..]);
    p
}

fn save(path: &str, p: &[f32]) {
    let bytes: Vec<u8> = p.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(format!("{path}.floats"), bytes).unwrap();
    weights::write(path, p);
}

//A folder of positions, walked through in batches, again and again.
struct Source<'a> {
    name: &'a str,
    positions: Positions,
    test: Vec<Position>,
    size: usize,                //of its part of a batch
    at: usize,
}

impl<'a> Source<'a> {
    fn open(name: &'a str, size: usize) -> Source<'a> {
        let positions = Positions::open(name);
        let first = positions.len().checked_sub(2 * HELD_OUT).expect("too few positions") + HELD_OUT;
        let mut test = Vec::new();
        while first + test.len() < positions.len() {
            test.extend(positions.slice(first + test.len(), HELD_OUT));
        }
        println!("{name}: {first} positions, {size} in a batch");
        //Another place each time, so that a run that goes on from another sees new ones.
        let seed = std::time::SystemTime::UNIX_EPOCH.elapsed().unwrap().as_nanos() as u64;
        let at = Rng(seed).below(first as u64) as usize;
        Source { name, positions, test, size, at }
    }

    fn next(&mut self) -> &'static [Position] {
        if self.at + self.size > self.positions.len() - HELD_OUT {
            self.at = 0;
        }
        let batch = self.positions.slice(self.at, self.size);
        self.at += self.size;
        batch
    }
}

pub fn train(out: &str, options: &Options) {
    let threads = thread::available_parallelism().unwrap().get();
    let shares: f64 = options.from.iter().map(|(_, share)| share).sum();
    let mut sources: Vec<Source> = options.from.iter()
        .map(|&(dir, share)| Source::open(dir, (options.batch as f64 * share / shares) as usize))
        .collect();

    let mut p = options.start.map_or_else(initial, read);
    let (mut mean, mut square) = (vec![0f32; PARAMETERS], vec![0f32; PARAMETERS]);
    let mut gradients = vec![vec![0f32; PARAMETERS]; threads];
    let steps = (options.millions * 1e6 / options.batch as f64) as usize;
    let (start, result) = (Instant::now(), options.result);
    for step in 1..=steps {
        let batches: Vec<_> = sources.iter_mut().map(|s| s.next()).collect();
        thread::scope(|s| {
            for (i, gradient) in gradients.iter_mut().enumerate() {
                let (p, batches) = (&p, &batches);
                s.spawn(move || {
                    gradient.fill(0.0);
                    for batch in batches {
                        let n = batch.len();
                        let part = &batch[n * i / threads..n * (i + 1) / threads];
                        pass(p, part, result, Some(&mut *gradient));
                    }
                });
            }
        });

        //Adam, with the rate falling along a cosine after a short warm-up
        let done = step as f32 / steps as f32;
        let fall = 0.5 * (1.0 + (std::f32::consts::PI * done).cos());
        let rate = (LAST_RATE + (options.rate - LAST_RATE) * fall) * (step as f32 / 500.0).min(1.0);
        let unbias = [0.9f32, 0.999].map(|decay| 1.0 / (1.0 - decay.powi(step as i32)));
        const PIECE: usize = 4096;
        let share = PARAMETERS.div_ceil(PIECE).div_ceil(threads) * PIECE;
        thread::scope(|s| {
            let parts = p.chunks_mut(share).zip(mean.chunks_mut(share)).zip(square.chunks_mut(share));
            for (i, ((p, mean), square)) in parts.enumerate() {
                let gradients = &gradients;
                s.spawn(move || {
                    //in pieces that fit the cache
                    let pieces = p.chunks_mut(PIECE).zip(mean.chunks_mut(PIECE)).zip(square.chunks_mut(PIECE));
                    for (j, ((p, mean), square)) in pieces.enumerate() {
                        let at = i * share + j * PIECE;
                        let mut total = [0f32; PIECE];
                        let total = &mut total[..p.len()];
                        for gradient in gradients {
                            sum_up(total, &gradient[at..][..p.len()]);
                        }
                        for (((p, m), v), g) in p.iter_mut().zip(mean).zip(square).zip(total) {
                            let g = *g / options.batch as f32;
                            *m = 0.9 * *m + 0.1 * g;
                            *v = 0.999 * *v + 0.001 * g * g;
                            *p -= rate * *m * unbias[0] / ((*v * unbias[1]).sqrt() + 1e-8);
                        }
                        let (early, later) = p.split_at_mut(B1.saturating_sub(at).min(p.len()));
                        early.iter_mut().for_each(|w| *w = w.clamp(-LARGEST, LARGEST));
                        later.iter_mut().for_each(|w| *w = w.clamp(-LARGEST_LATER, LARGEST_LATER));
                    }
                });
            }
        });

        if step % (steps / 20).max(1) == 0 || step == steps {
            print!("{:3.0}%  {:.0}s  error", 100.0 * done, start.elapsed().as_secs_f64());
            for source in &sources {
                let name = source.name.rsplit('/').next().unwrap();
                print!("  {name} {:.5}", mean_error(&p, source, result, threads));
            }
            println!();
            save(out, &p);
        }
    }
}

//Compares networks on the last positions of a folder, which training leaves out: how
//large their evaluations are on average, and their mean squared error in expected
//results, as they are and with the scale that suits them best.
pub fn compare(dir: &str, paths: &[&str]) {
    use crate::ab::Evaluator;
    let positions = Positions::open(dir);
    let (mut held_out, end) = (Vec::<Position>::new(), positions.len());
    let first = end - HELD_OUT.min(end);
    while first + held_out.len() < end {
        held_out.extend(positions.slice(first + held_out.len(), HELD_OUT));
    }
    let cases: Vec<(cozy_chess::Board, f32)> =
        held_out.iter().filter_map(|p| Some((p.board()?, target(p, 0.0)))).collect();
    for path in paths {
        let net = weights::read(path);
        let values: Vec<f32> =
            cases.iter().map(|(board, _)| net.eval(&net.root(board), board) as f32).collect();
        let error = |scale: f32| {
            let misses = values.iter().zip(&cases).map(|(v, case)| sigmoid(*v * scale / 121.2) - case.1);
            misses.map(|miss| (miss * miss) as f64).sum::<f64>() / cases.len() as f64
        };
        let size = values.iter().map(|v| v.abs().min(1000.0)).sum::<f32>() / cases.len() as f32;
        let scales = (4..40).map(|i| i as f32 / 10.0);
        let best = scales.min_by(|&a: &f32, &b: &f32| error(a).total_cmp(&error(b))).unwrap();
        println!("{path}: size {size:.1}, error {:.5}, scaled by {best:.1} {:.5}", error(1.0), error(best));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ab::Evaluator;

    const FENS: [&str; 4] = [
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w - - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1",
        "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N2N2/PP2BPPP/R1BQ1RK1 b - - 0 9",
        "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
    ];

    #[test]
    fn gradient_matches_small_steps() {
        let mut p = initial();
        let positions: Vec<_> =
            FENS.iter().map(|f| Position::from_board(&f.parse().unwrap(), 9000, -1)).collect();
        let mut g = vec![0.0; PARAMETERS];
        pass(&p, &positions, 0.3, Some(&mut g));
        let mut rng = Rng(3);
        for (range, step) in LAYOUT.iter().scan(0, |from, &to| {
            let range = *from..to;
            *from = to;
            Some(range)
        }).zip([3e-3f32; 8]) {
            //the parameters of this kind that matter most here, and one at random
            let mut order: Vec<usize> = range.clone().collect();
            order.sort_by(|&a, &b| g[b].abs().total_cmp(&g[a].abs()));
            for i in [order[0], order[order.len().min(40) - 1], range.start + rng.below(range.len() as u64) as usize] {
                let old = p[i];
                let mut error = |x: f32| {
                    p[i] = x;
                    pass(&p, &positions, 0.3, None)
                };
                let slope = (error(old + step) - error(old - step)) / (2.0 * step as f64);
                p[i] = old;
                assert!((slope - g[i] as f64).abs() < 0.02 * slope.abs() + 2e-4,
                        "parameter {i}: {slope} {}", g[i]);
            }
        }
    }

    //The engine's integers come out within a few centipawns of the trainer's floats.
    #[test]
    fn integers_match_floats() {
        let p = initial();
        let path = std::env::temp_dir().join(format!("deep-train-test-{}", std::process::id()));
        let path = path.to_str().unwrap();
        weights::write(path, &p);
        let net = weights::read(path);
        std::fs::remove_file(path).unwrap();
        for fen in FENS {
            let board: cozy_chess::Board = fen.parse().unwrap();
            let position = Position::from_board(&board, 0, 0);
            //with a target of a half, the error gives the chance away
            let miss = pass(&p, &[position], 0.0, None).sqrt();
            let logit = ((0.5 + miss) / (0.5 - miss)).ln();
            let centipawns = net.eval(&net.root(&board), &board).abs() as f64;
            assert!((centipawns - logit * 121.2).abs() < 4.0, "{fen}: {centipawns} {logit}");
        }
    }
}
