//The trainer. The network is small and its input sparse, so loops over per-thread
//gradients are several times faster on a CPU than PyTorch.

use std::thread;
use std::time::Instant;

use crate::data::{Position, Positions, Rng, CERTAIN, MEN, UNKNOWN};
use crate::valuenet::{HIDDEN, INPUTS, OUTPUTS};
use crate::weights;

const HELD_OUT: usize = 1 << 17;        //of each source's end, for measuring the error
const LARGEST: f32 = 1.98;              //what the integer version can hold
const LAST_RATE: f32 = 2e-5;
//The network's output, 400 centipawns to 1, times this is the logit of the expected
//result.
pub const SCALE: f32 = 3.3;

//Parameters are one array: inputs [768, HIDDEN], bias [HIDDEN], outputs
//[8, 2 * HIDDEN], output bias [8].
const BIAS: usize = INPUTS * HIDDEN;
const OUT: usize = BIAS + HIDDEN;
const OUT_BIAS: usize = OUT + OUTPUTS * 2 * HIDDEN;
const PARAMETERS: usize = OUT_BIAS + OUTPUTS;

pub struct Options<'a> {
    from: Vec<(&'a str, f64)>,  //folders, and the share of samples to take from each
    millions: f64,              //training samples; positions are used repeatedly
    result: f32,                //weight of the game's result in the target
    rate: f32,
    batch: usize,
    start: Option<&'a str>,     //weights to go on from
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

fn add(to: &mut [f32], from: &[f32]) {
    for (to, from) in to.iter_mut().zip(from) {
        *to += from;
    }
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
//board from its end, mirrored if its king is on files a-d. Returns how many.
fn rows(p: &Position, own: &mut [usize; MEN], other: &mut [usize; MEN]) -> usize {
    let count = p.men(own);
    let king = |kind: usize| own[..count].iter().find(|&&m| m / 64 == kind).map_or(0, |&m| m % 64);
    let mirror = |king: usize| if king % 8 < 4 { 7 } else { 0 };
    let (own_flip, other_flip) = (mirror(king(5)), 56 ^ mirror(king(11)));
    for i in 0..count {
        let man = own[i];
        own[i] = man ^ own_flip;
        other[i] = ((man + 384) % 768) ^ other_flip;
    }
    count
}

const BLOCK: usize = 64;                //sums worked on at a time, to stay in registers

//to = bias + the rows of the input weights
#[inline(always)]
fn gather(p: &[f32], rows: &[usize], to: &mut [f32]) {
    for (b, to) in to.chunks_exact_mut(BLOCK).enumerate() {
        let at = b * BLOCK;
        let mut sums: [f32; BLOCK] = p[BIAS + at..][..BLOCK].try_into().unwrap();
        for &row in rows {
            let w: &[f32; BLOCK] = p[row * HIDDEN + at..][..BLOCK].try_into().unwrap();
            for i in 0..BLOCK {
                sums[i] += w[i];
            }
        }
        to.copy_from_slice(&sums);
    }
}

//Adds `from` to the rows of the gradient.
#[inline(always)]
fn scatter(gradient: &mut [f32], rows: &[usize], from: &[f32]) {
    for (b, from) in from.chunks_exact(BLOCK).enumerate() {
        let from: [f32; BLOCK] = from.try_into().unwrap();
        for &row in rows {
            let g: &mut [f32; BLOCK] =
                (&mut gradient[row * HIDDEN + b * BLOCK..][..BLOCK]).try_into().unwrap();
            for i in 0..BLOCK {
                g[i] += from[i];
            }
        }
    }
}

//The summed squared error in expected results. Adds up its gradient if asked to.
fn pass(p: &[f32], positions: &[Position], result: f32, mut gradient: Option<&mut [f32]>) -> f64 {
    let (mut own, mut other) = ([0; MEN], [0; MEN]);
    let mut sums = vec![0f32; 2 * HIDDEN];
    let mut active = vec![0f32; 2 * HIDDEN];
    let mut back = vec![0f32; 2 * HIDDEN];
    let mut error = 0.0;
    for position in positions {
        let count = rows(position, &mut own, &mut other);
        let (own, other) = (&own[..count], &other[..count]);
        let output = (count - 2) / 4;
        {
            let (a, b) = sums.split_at_mut(HIDDEN);
            gather(p, own, a);
            gather(p, other, b);
        }
        let weights = &p[OUT + output * 2 * HIDDEN..][..2 * HIDDEN];
        let mut lanes = [0f32; 16];
        for ((sums, active), weights) in
            sums.chunks_exact(16).zip(active.chunks_exact_mut(16)).zip(weights.chunks_exact(16))
        {
            for i in 0..16 {
                active[i] = sums[i].clamp(0.0, 1.0);
                lanes[i] += active[i] * active[i] * weights[i];
            }
        }
        let chance = sigmoid(SCALE * (lanes.iter().sum::<f32>() + p[OUT_BIAS + output]));
        let miss = chance - target(position, result);
        error += (miss * miss) as f64;

        let Some(gradient) = gradient.as_deref_mut() else { continue };
        let slope = SCALE * 2.0 * miss * chance * (1.0 - chance);
        gradient[OUT_BIAS + output] += slope;
        for (g, &x) in gradient[OUT + output * 2 * HIDDEN..][..2 * HIDDEN].iter_mut().zip(&active) {
            *g += slope * x * x;
        }
        for (((back, &sum), &w), &x) in back.iter_mut().zip(&sums).zip(weights).zip(&active) {
            *back = if sum > 0.0 && sum < 1.0 { 2.0 * slope * w * x } else { 0.0 };
        }
        let (a, b) = back.split_at(HIDDEN);
        add(&mut gradient[BIAS..OUT], a);
        add(&mut gradient[BIAS..OUT], b);
        scatter(gradient, own, a);
        scatter(gradient, other, b);
    }
    error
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
    p[..BIAS].fill_with(|| random(0.06));
    p[BIAS..OUT].fill(0.1);
    p[OUT..OUT_BIAS].fill_with(|| random(0.05));
    p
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
        println!("{name}: {} positions, {size} in a batch", first);
        Source { name, positions, test, size, at: 0 }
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

    let mut p = options.start.map_or_else(initial, weights::read_floats);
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
        let size = PARAMETERS.div_ceil(threads);
        thread::scope(|s| {
            let parts = p.chunks_mut(size).zip(mean.chunks_mut(size)).zip(square.chunks_mut(size));
            for (i, ((p, mean), square)) in parts.enumerate() {
                let gradients = &gradients;
                s.spawn(move || {
                    let mut total = vec![0f32; p.len()];
                    for gradient in gradients {
                        add(&mut total, &gradient[i * size..][..p.len()]);
                    }
                    for (((p, m), v), g) in p.iter_mut().zip(mean).zip(square).zip(total) {
                        let g = g / options.batch as f32;
                        *m = 0.9 * *m + 0.1 * g;
                        *v = 0.999 * *v + 0.001 * g * g;
                        let change = rate * *m * unbias[0] / ((*v * unbias[1]).sqrt() + 1e-8);
                        *p = (*p - change).clamp(-LARGEST, LARGEST);
                    }
                });
            }
        });

        if step % (steps / 20).max(1) == 0 || step == steps {
            print!("{:3.0}%  {:.0}s  error", 100.0 * done, start.elapsed().as_secs_f64());
            for source in &sources {
                print!("  {} {:.5}", source.name, mean_error(&p, source, result, threads));
            }
            println!();
            weights::write(out, &p[..BIAS], &p[BIAS..OUT], &p[OUT..OUT_BIAS], &p[OUT_BIAS..]);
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
