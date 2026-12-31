//The trainer. The network is small and its input sparse, so plain loops over
//per-thread gradients are several times faster on a CPU than PyTorch.

use std::thread;
use std::time::Instant;

use crate::data::{Positions, MEN, NONE};
use crate::valuenet::{HIDDEN, INPUTS, OUTPUTS};
use crate::weights;

const BATCH: usize = 16_384;
const HELD_OUT: usize = 1 << 18;        //of each source, for measuring the error
const LARGEST: f32 = 1.98;              //what the integer version can hold
const CP: f32 = 400.0;                  //centipawns to an output of 1
const FIRST_RATE: f32 = 1e-3;
const LAST_RATE: f32 = 2e-5;

//Parameters are one array: inputs [768, HIDDEN], bias [HIDDEN], outputs
//[8, 2 * HIDDEN], output bias [8].
const BIAS: usize = INPUTS * HIDDEN;
const OUT: usize = BIAS + HIDDEN;
const OUT_BIAS: usize = OUT + OUTPUTS * 2 * HIDDEN;
const PARAMETERS: usize = OUT_BIAS + OUTPUTS;

pub struct Options<'a> {
    games: &'a str,
    search: &'a str,
    millions: f64,              //training samples; positions are used repeatedly
    share: f64,                 //of the samples that come from searches
}

impl<'a> Options<'a> {
    pub fn parse(args: &[&'a str]) -> Options<'a> {
        let mut options = Options { games: "", search: "", millions: 600.0, share: 0.6 };
        for pair in args.chunks(2) {
            match *pair {
                ["--games", dir] => options.games = dir,
                ["--search", dir] => options.search = dir,
                ["--millions", n] => options.millions = n.parse().expect("--millions"),
                ["--share", x] => options.share = x.parse().expect("--share"),
                _ => panic!("unknown option {pair:?}"),
            }
        }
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

//Both sides' rows in the input weights, as valuenet numbers them: each side sees the
//board from its end, mirrored if its king is on files a-d. Returns how many.
fn rows(men: &[u16; MEN], own: &mut [usize; MEN], other: &mut [usize; MEN]) -> usize {
    let count = men.iter().position(|&m| m == NONE).unwrap_or(MEN);
    let king = |index: u16| men.iter().find(|&&m| m / 64 == index).map_or(0, |&m| m as usize % 64);
    let mirror = |king: usize| if king % 8 < 4 { 7 } else { 0 };
    let (own_flip, other_flip) = (mirror(king(5)), 56 ^ mirror(king(11)));
    for i in 0..count {
        let man = men[i] as usize;
        own[i] = man ^ own_flip;
        other[i] = ((man + 384) % 768) ^ other_flip;
    }
    count
}

//The summed squared error in winning chances. Adds up its gradient if asked to.
fn pass(p: &[f32], positions: Positions, mut gradient: Option<&mut [f32]>) -> f64 {
    let (mut own, mut other) = ([0; MEN], [0; MEN]);
    let mut sums = vec![0f32; 2 * HIDDEN];
    let mut active = vec![0f32; 2 * HIDDEN];
    let mut back = vec![0f32; 2 * HIDDEN];
    let mut error = 0.0;
    for (men, &score) in positions.inputs.iter().zip(positions.scores) {
        let count = rows(men, &mut own, &mut other);
        let output = (count - 2) / 4;
        {
            let (a, b) = sums.split_at_mut(HIDDEN);
            a.copy_from_slice(&p[BIAS..OUT]);
            b.copy_from_slice(&p[BIAS..OUT]);
            for i in 0..count {
                add(a, &p[own[i] * HIDDEN..][..HIDDEN]);
                add(b, &p[other[i] * HIDDEN..][..HIDDEN]);
            }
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
        let chance = sigmoid(lanes.iter().sum::<f32>() + p[OUT_BIAS + output]);
        let miss = chance - sigmoid(score as f32 / CP);
        error += (miss * miss) as f64;

        let Some(gradient) = gradient.as_deref_mut() else { continue };
        let slope = 2.0 * miss * chance * (1.0 - chance);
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
        for i in 0..count {
            add(&mut gradient[own[i] * HIDDEN..][..HIDDEN], a);
            add(&mut gradient[other[i] * HIDDEN..][..HIDDEN], b);
        }
    }
    error
}

fn mean_error(p: &[f32], positions: Positions, threads: usize) -> f64 {
    let n = positions.len();
    let total: f64 = thread::scope(|s| {
        let parts: Vec<_> = (0..threads)
            .map(|i| positions.range(n * i / threads, n * (i + 1) / threads))
            .map(|part| s.spawn(move || pass(p, part, None)))
            .collect();
        parts.into_iter().map(|t| t.join().unwrap()).sum()
    });
    total / n as f64
}

fn initial() -> Vec<f32> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut random = |size: f32| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 40) as f32 / (1 << 24) as f32 * 2.0 - 1.0) * size
    };
    let mut p = vec![0.0; PARAMETERS];
    p[..BIAS].fill_with(|| random(0.06));
    p[BIAS..OUT].fill(0.1);
    p[OUT..OUT_BIAS].fill_with(|| random(0.05));
    p
}

//Walks through a source in batches, starting over at a different offset.
struct Batches {
    from: Positions,
    size: usize,
    at: usize,
    rounds: usize,
}

impl Batches {
    fn next(&mut self) -> Positions {
        if self.at + self.size > self.from.len() {
            self.rounds += 1;
            self.at = self.rounds * 7919 % self.size.max(1);
        }
        self.at += self.size;
        self.from.range(self.at - self.size, self.at)
    }
}

pub fn train(out: &str, options: &Options) {
    let threads = thread::available_parallelism().unwrap().get();
    let split = |dir| {
        let all = Positions::open(dir);
        let n = all.len().checked_sub(HELD_OUT).expect("too few positions");
        (all.range(0, n), all.range(n, all.len()))
    };
    let ((games, games_test), (search, search_test)) = (split(options.games), split(options.search));
    println!("{} positions from games, {} from searches", games.len(), search.len());
    let from_search = (BATCH as f64 * options.share) as usize;
    let mut sources = [
        Batches { from: games, size: BATCH - from_search, at: 0, rounds: 0 },
        Batches { from: search, size: from_search, at: 0, rounds: 0 },
    ];

    let mut p = initial();
    let (mut mean, mut square) = (vec![0f32; PARAMETERS], vec![0f32; PARAMETERS]);
    let mut gradients = vec![vec![0f32; PARAMETERS]; threads];
    let steps = (options.millions * 1e6 / BATCH as f64) as usize;
    let start = Instant::now();
    for step in 1..=steps {
        let batches = sources.each_mut().map(|s| s.next());
        thread::scope(|s| {
            for (i, gradient) in gradients.iter_mut().enumerate() {
                let p = &p;
                s.spawn(move || {
                    gradient.fill(0.0);
                    for batch in batches {
                        let n = batch.len();
                        let part = batch.range(n * i / threads, n * (i + 1) / threads);
                        pass(p, part, Some(&mut *gradient));
                    }
                });
            }
        });

        //Adam, with the rate falling along a cosine after a short warm-up
        let done = step as f32 / steps as f32;
        let fall = 0.5 * (1.0 + (std::f32::consts::PI * done).cos());
        let rate = (LAST_RATE + (FIRST_RATE - LAST_RATE) * fall) * (step as f32 / 500.0).min(1.0);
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
                        let g = g / BATCH as f32;
                        *m = 0.9 * *m + 0.1 * g;
                        *v = 0.999 * *v + 0.001 * g * g;
                        let change = rate * *m * unbias[0] / ((*v * unbias[1]).sqrt() + 1e-8);
                        *p = (*p - change).clamp(-LARGEST, LARGEST);
                    }
                });
            }
        });

        if step % (steps / 20).max(1) == 0 || step == steps {
            let errors = [games_test, search_test].map(|test| mean_error(&p, test, threads));
            println!(
                "{:3.0}%  error on games {:.5}, on searches {:.5}  {:.0}s",
                100.0 * done, errors[0], errors[1], start.elapsed().as_secs_f64()
            );
            weights::write(out, &p[..BIAS], &p[BIAS..OUT], &p[OUT..OUT_BIAS], &p[OUT_BIAS..]);
        }
    }
}
