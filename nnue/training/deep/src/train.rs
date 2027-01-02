//The trainer. Most of the network's input is empty, so loops over per-thread
//gradients are several times faster on a CPU than PyTorch. valuenet.rs describes the
//network; here it is in floating point, with an activation of 1 for every full scale.

use std::thread;
use std::time::Instant;

use crate::kernels::{add_rows, add_times, dot, dots, pair, pair_back, spread, STRIP};
use crate::data::{Position, Positions, Rng, CERTAIN, MEN, UNKNOWN};
use crate::valuenet::{zone, FIRST, INPUTS, OUTPUTS, SECOND, SUMS, ZONES};
use crate::weights;

const HELD_OUT: usize = 1 << 17;        //of each source's end, for measuring the error
const LAST_RATE: f32 = 1e-5;
//What the integer version can hold: the inputs and the first layer, then the others.
const LARGEST: f32 = 1.98;
const LARGEST_LATER: f32 = 7.99;

const STRIPS: usize = SUMS / STRIP;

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

//In training, the inputs' weights and the bias are kept a strip of columns at a time:
//[STRIPS, INPUTS + 1, STRIP], the bias last. With whole rows, 4 KB apart, the parts that
//are used together would all want the same places in the cache.
fn to_strips(p: &[f32]) -> Floats {
    let mut to = zeros(PARAMETERS);
    to[W1..].copy_from_slice(&p[W1..]);
    for (i, part) in to[..W1].chunks_exact_mut(STRIP).enumerate() {
        let (strip, row) = (i / (INPUTS + 1), i % (INPUTS + 1));
        part.copy_from_slice(&p[row * SUMS + strip * STRIP..][..STRIP]);
    }
    to
}

fn from_strips(p: &[f32]) -> Vec<f32> {
    let mut to = p.to_vec();
    for (i, part) in p[..W1].chunks_exact(STRIP).enumerate() {
        let (strip, row) = (i / (INPUTS + 1), i % (INPUTS + 1));
        to[row * SUMS + strip * STRIP..][..STRIP].copy_from_slice(part);
    }
    to
}

//Numbers that start at a cache line. Vectors that lie across two take twice as long.
struct Floats {
    lines: Vec<Line>,
    len: usize,
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([f32; 16]);

fn zeros(len: usize) -> Floats {
    Floats { lines: vec![Line([0.0; 16]); len.div_ceil(16)], len }
}

impl std::ops::Deref for Floats {
    type Target = [f32];

    fn deref(&self) -> &[f32] {
        //Safety: a Line is 16 floats without gaps, and there are at least `len` of them.
        unsafe { std::slice::from_raw_parts(self.lines.as_ptr() as *const f32, self.len) }
    }
}

impl std::ops::DerefMut for Floats {
    fn deref_mut(&mut self) -> &mut [f32] {
        //Safety: as above.
        unsafe { std::slice::from_raw_parts_mut(self.lines.as_mut_ptr() as *mut f32, self.len) }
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
fn rows(p: &Position, own: &mut [u32; MEN], other: &mut [u32; MEN]) -> usize {
    let mut men = [0; MEN];
    let count = p.men(&mut men);
    let king = |kind: usize| men[..count].iter().find(|&&m| m / 64 == kind).map_or(0, |&m| m % 64);
    let mirror = |king: usize| if king % 8 < 4 { 7 } else { 0 };
    let (own_king, other_king) = (king(5), king(11) ^ 56);
    let (own_flip, other_flip) = (mirror(own_king), 56 ^ mirror(other_king));
    let own_zone = 768 * zone(own_king ^ own_flip);
    let other_zone = 768 * zone(other_king ^ mirror(other_king));
    for (i, man) in men[..count].iter().enumerate() {
        own[i] = (own_zone + (man ^ own_flip)) as u32;
        other[i] = (other_zone + (((man + 384) % 768) ^ other_flip)) as u32;
    }
    count
}

//Positions worked on together. Most of the time goes into fetching weights from memory,
//so everything that uses the same ones is done at once: a strip of columns at a time for
//the inputs, and the positions with the same output for the layer after them.
const GROUP: usize = 256;

//One thread's part of the gradient, and which inputs' rows of it aren't all 0: with king
//zones, a batch needs only some of them.
struct Gradient {
    sum: Floats,
    used: Vec<bool>,            //[INPUTS + 1]; the bias always is
}

impl Gradient {
    fn new() -> Gradient {
        let mut used = vec![false; INPUTS + 1];
        used[INPUTS] = true;
        Gradient { sum: zeros(PARAMETERS), used }
    }
}

//The working memory of a pass.
struct Work {
    sums: Floats,             //[STRIPS, 2 * GROUP, STRIP], and on the way back their slopes
    pairs: Floats,            //[4, SUMS]
    back_pairs: Floats,
    rows: Vec<[u32; MEN]>,      //[GROUP, 2]
    counts: Vec<usize>,         //of men
    places: Vec<u32>,           //the sums that each row is part of, row after row
    starts: Vec<u32>,           //of each row in places
}

//The layers after the sums, for up to 4 positions with the same number of men / 4. Adds up
//their squared errors, and if asked to their gradient, leaving the slopes of the sums
//in their place.
#[inline(always)]
fn layers(
    p: &[f32], positions: &[Position], group: &[usize], output: usize, result: f32,
    work: &mut Work, gradient: Option<&mut [f32]>,
) -> f64 {
    let Work { sums, pairs, back_pairs, .. } = work;
    //A sum is paired with the one half of them further on.
    let (sums, partners) = sums.split_at_mut(STRIPS / 2 * 2 * GROUP * STRIP);
    let places = |k: usize| {
        (0..STRIPS).map(move |i| {
            let (side, strip) = (i / (STRIPS / 2), i % (STRIPS / 2));
            ((strip * 2 * GROUP + 2 * group[k] + side) * STRIP, k * SUMS + i * STRIP)
        })
    };
    for k in 0..group.len() {
        for (from, to) in places(k) {
            pair(&sums[from..][..STRIP], &partners[from..][..STRIP], &mut pairs[to..][..STRIP]);
        }
    }
    let w1 = &p[W1 + output * FIRST * SUMS..][..FIRST * SUMS];
    let mut h1 = [[0f32; FIRST]; 4];
    for i in 0..FIRST {
        let sum = dots(&w1[i * SUMS..][..SUMS], pairs);
        for k in 0..4 {
            h1[k][i] = p[B1 + output * FIRST + i] + sum[k];
        }
    }
    let w2 = &p[W2 + output * SECOND * 2 * FIRST..][..SECOND * 2 * FIRST];
    let w3 = &p[W3 + output * SECOND..][..SECOND];
    let mut slopes = [[0f32; 4]; FIRST];
    let mut error = 0.0;
    let mut gradient = gradient;
    for k in 0..group.len() {
        let h1 = &h1[k];
        let mut x1 = [0f32; 2 * FIRST];
        for i in 0..FIRST {
            x1[i] = h1[i].clamp(0.0, 1.0);
            x1[FIRST + i] = (h1[i] * h1[i]).min(1.0);
        }
        let mut h2 = [0f32; SECOND];
        let mut x2 = [0f32; SECOND];
        for i in 0..SECOND {
            h2[i] = p[B2 + output * SECOND + i] + dot(&w2[i * 2 * FIRST..][..2 * FIRST], &x1);
            x2[i] = h2[i].clamp(0.0, 1.0);
        }
        let chance = sigmoid(p[B3 + output] + dot(w3, &x2));
        let miss = chance - target(&positions[group[k]], result);
        error += (miss * miss) as f64;

        let Some(g) = gradient.as_deref_mut() else { continue };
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
        for i in 0..FIRST {
            let slope = &mut slopes[i][k];
            if h1[i] > 0.0 && h1[i] < 1.0 {
                *slope += back1[i];
            }
            if h1[i].abs() < 1.0 {
                *slope += back1[FIRST + i] * 2.0 * h1[i];
            }
            g[B1 + output * FIRST + i] += *slope;
        }
    }
    let Some(g) = gradient else { return error };
    back_pairs.fill(0.0);
    for (i, slopes) in slopes.iter().enumerate() {
        if *slopes != [0.0; 4] {
            let g = &mut g[W1 + (output * FIRST + i) * SUMS..][..SUMS];
            spread(g, &w1[i * SUMS..][..SUMS], slopes, pairs, back_pairs);
        }
    }
    for k in 0..group.len() {
        for (to, from) in places(k) {
            let slopes = &back_pairs[from..][..STRIP];
            pair_back(&mut sums[to..][..STRIP], &mut partners[to..][..STRIP], slopes);
        }
    }
    error
}

//The summed squared error in expected results. Adds up its gradient if asked to. Both
//have the inputs in strips.
fn pass(p: &[f32], positions: &[&[Position]], result: f32, mut gradient: Option<&mut Gradient>) -> f64 {
    let mut work = Work {
        sums: zeros(GROUP * 2 * SUMS),
        pairs: zeros(4 * SUMS),
        back_pairs: zeros(4 * SUMS),
        rows: vec![[0; MEN]; 2 * GROUP],
        counts: vec![0; GROUP],
        places: vec![0; 2 * GROUP * MEN],
        starts: vec![0; INPUTS + 1],
    };
    let mut error = 0.0;
    let mut left = positions.iter().copied().flatten().copied();
    let mut positions = Vec::with_capacity(GROUP);
    loop {
        positions.clear();
        positions.extend(left.by_ref().take(GROUP));
        if positions.is_empty() {
            return error;
        }
        for (i, position) in positions.iter().enumerate() {
            let [own, other] = &mut work.rows[2 * i..][..2] else { unreachable!() };
            work.counts[i] = rows(position, own, other);
        }
        let sides = 2 * positions.len();
        for (weights, sums) in p[..W1].chunks_exact((INPUTS + 1) * STRIP)
            .zip(work.sums.chunks_exact_mut(2 * GROUP * STRIP))
        {
            for (side, sums) in sums.chunks_exact_mut(STRIP).take(sides).enumerate() {
                sums.copy_from_slice(&weights[INPUTS * STRIP..]);
                add_rows(sums, weights, &work.rows[side][..work.counts[side / 2]]);
            }
        }

        let mut order = [0; GROUP];
        let mut total = 0;
        for output in 0..OUTPUTS {
            let first = total;
            for i in 0..positions.len() {
                if (work.counts[i] - 2) / 4 == output {
                    order[total] = i;
                    total += 1;
                }
            }
            for group in order[first..total].chunks(4) {
                let g = gradient.as_deref_mut().map(|g| &mut g.sum[..]);
                error += layers(p, &positions, group, output, result, &mut work, g);
            }
        }
        assert_eq!(total, positions.len(), "a position has more than 32 men or fewer than 2");

        let Some(g) = gradient.as_deref_mut() else { continue };
        //which sums each row is part of
        let Work { sums, rows, counts, places, starts, .. } = &mut work;
        starts.fill(0);
        for side in 0..sides {
            rows[side][..counts[side / 2]].iter().for_each(|&row| starts[row as usize + 1] += 1);
        }
        for row in 0..INPUTS {
            g.used[row] |= starts[row + 1] > 0;
            starts[row + 1] += starts[row];
        }
        for side in 0..sides {
            for &row in &rows[side][..counts[side / 2]] {
                places[starts[row as usize] as usize] = side as u32;
                starts[row as usize] += 1;      //now the start of the next row
            }
        }
        let all: [u32; 2 * GROUP] = std::array::from_fn(|side| side as u32);
        for (g, slopes) in g.sum[..W1].chunks_exact_mut((INPUTS + 1) * STRIP)
            .zip(sums.chunks_exact(2 * GROUP * STRIP))
        {
            let mut first = 0;
            for (g, &end) in g.chunks_exact_mut(STRIP).zip(&starts[..INPUTS]) {
                if end > first {
                    add_rows(g, slopes, &places[first as usize..end as usize]);
                    first = end;
                }
            }
            add_rows(&mut g[INPUTS * STRIP..], slopes, &all[..sides]);
        }
    }
}

//A step of Adam for one parameter: changes the running means of its slope `g` and returns
//how far to go down.
struct Adam {
    rate: f32,
    unbias: [f32; 2],
    batch: f32,
}

impl Adam {
    #[inline(always)]
    fn step(&self, g: f32, mean: &mut f32, square: &mut f32) -> f32 {
        let g = g / self.batch;
        *mean = 0.9 * *mean + 0.1 * g;
        *square = 0.999 * *square + 0.001 * g * g;
        self.rate * *mean * self.unbias[0] / ((*square * self.unbias[1]).sqrt() + 1e-8)
    }

    fn apply(&self, largest: f32, p: &mut [f32], mean: &mut [f32], square: &mut [f32], g: &[f32]) {
        for (((p, mean), square), &g) in p.iter_mut().zip(mean).zip(square).zip(g) {
            *p = (*p - self.step(g, mean, square)).clamp(-largest, largest);
        }
    }
}

//The inputs' weights are the sum of a part that all king zones share and one of each
//zone's own, so that what a man is worth anywhere isn't learned eight times over. Only
//the sum is stored: Adam's steps don't depend on where the two parts are. What it
//remembers about the shared part comes after all the parameters, in strips as well.
const SHARED: usize = 768 * SUMS;

fn update(adam: &Adam, p: &mut [f32], mean: &mut [f32], square: &mut [f32], gradients: &mut [Gradient]) {
    const IN_STRIP: usize = (INPUTS + 1) * STRIP;
    const ROWS: usize = 16;             //worked on together, in every zone: they fit the cache
    const BLOCK: usize = ROWS * STRIP;
    let (p, later) = p.split_at_mut(W1);
    let split = |x| {
        let (x, later): (&mut [f32], _) = <[f32]>::split_at_mut(x, W1);
        let (later, shared) = later.split_at_mut(PARAMETERS - W1);
        (x, later, shared)
    };
    let ((mean, mean_later, mean_shared), (square, square_later, square_shared)) = (split(mean), split(square));

    let mut total = vec![0f32; later.len()];
    for gradient in gradients.iter_mut() {
        sum_up(&mut total, &gradient.sum[W1..]);
        gradient.sum[W1..].fill(0.0);
    }
    let at = B1 - W1;
    for (range, largest) in [(0..at, LARGEST), (at..later.len(), LARGEST_LATER)] {
        let r = || range.clone();
        adam.apply(largest, &mut later[r()], &mut mean_later[r()], &mut square_later[r()], &total[r()]);
    }

    let threads = gradients.len();
    let (mut sums, used): (Vec<_>, Vec<_>) =
        gradients.iter_mut().map(|g| (g.sum[..W1].chunks_mut(IN_STRIP), &g.used)).unzip();
    let mut work: Vec<Vec<_>> = (0..threads).map(|_| Vec::new()).collect();
    let strips = p.chunks_mut(IN_STRIP).zip(mean.chunks_mut(IN_STRIP)).zip(square.chunks_mut(IN_STRIP));
    let shared = mean_shared.chunks_mut(768 * STRIP).zip(square_shared.chunks_mut(768 * STRIP));
    for (i, (strip, shared)) in strips.zip(shared).enumerate() {
        let sums: Vec<&mut [f32]> = sums.iter_mut().map(|strips| strips.next().unwrap()).collect();
        work[i % threads].push((strip, shared, sums));
    }
    thread::scope(|s| {
        for work in work {
            let used = &used;
            s.spawn(move || for (((p, mean), square), (mean_shared, square_shared), mut sums) in work {
                let mut take = |row: usize, total: &mut [f32]| {
                    for (sum, used) in sums.iter_mut().zip(used) {
                        if used[row] {
                            let sum = &mut sum[row * STRIP..][..STRIP];
                            sum_up(total, sum);
                            sum.fill(0.0);
                        }
                    }
                };
                for first in (0..768).step_by(ROWS) {
                    let mut totals = [[0f32; BLOCK]; ZONES];
                    let mut shared = [0f32; BLOCK];
                    for (zone, total) in totals.iter_mut().enumerate() {
                        for (k, total) in total.chunks_exact_mut(STRIP).enumerate() {
                            take(zone * 768 + first + k, total);
                        }
                        sum_up(&mut shared, total);
                    }
                    let here = mean_shared[first * STRIP..].iter_mut().zip(&mut square_shared[first * STRIP..]);
                    for (shared, (mean, square)) in shared.iter_mut().zip(here) {
                        *shared = adam.step(*shared, mean, square);
                    }
                    for (zone, total) in totals.iter().enumerate() {
                        let at = (zone * 768 + first) * STRIP;
                        let p = p[at..][..BLOCK].iter_mut().zip(&shared);
                        let here = mean[at..][..BLOCK].iter_mut().zip(&mut square[at..][..BLOCK]);
                        for (((p, shared), (mean, square)), &g) in p.zip(here).zip(total) {
                            *p = (*p - shared - adam.step(g, mean, square)).clamp(-LARGEST, LARGEST);
                        }
                    }
                }
                let (bias, mut total) = (INPUTS * STRIP, [0f32; STRIP]);
                take(INPUTS, &mut total);
                adam.apply(LARGEST, &mut p[bias..], &mut mean[bias..], &mut square[bias..], &total);
            });
        }
    });
}

fn mean_error(p: &[f32], source: &Source, result: f32, threads: usize) -> f64 {
    let total: f64 = thread::scope(|s| {
        let parts: Vec<_> = source.test.chunks(source.test.len().div_ceil(threads))
            .map(|part| s.spawn(move || pass(p, &[part], result, None)))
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

    let mut p = to_strips(&options.start.map_or_else(initial, read));
    let (mut mean, mut square) = (zeros(PARAMETERS + SHARED), zeros(PARAMETERS + SHARED));
    let mut gradients: Vec<_> = (0..threads).map(|_| Gradient::new()).collect();
    let steps = (options.millions * 1e6 / options.batch as f64) as usize;
    let (start, result) = (Instant::now(), options.result);
    for step in 1..=steps {
        let batches: Vec<_> = sources.iter_mut().map(|s| s.next()).collect();
        thread::scope(|s| {
            for (i, gradient) in gradients.iter_mut().enumerate() {
                let (p, batches) = (&p, &batches);
                s.spawn(move || {
                    let parts: Vec<_> = batches.iter()
                        .map(|batch| &batch[batch.len() * i / threads..batch.len() * (i + 1) / threads])
                        .collect();
                    pass(p, &parts, result, Some(gradient));
                });
            }
        });

        //the rate falls along a cosine after a short warm-up
        let done = step as f32 / steps as f32;
        let fall = 0.5 * (1.0 + (std::f32::consts::PI * done).cos());
        let adam = Adam {
            rate: (LAST_RATE + (options.rate - LAST_RATE) * fall) * (step as f32 / 500.0).min(1.0),
            unbias: [0.9f32, 0.999].map(|decay| 1.0 / (1.0 - decay.powi(step as i32))),
            batch: options.batch as f32,
        };
        update(&adam, &mut p, &mut mean, &mut square, &mut gradients);
        gradients.iter_mut().for_each(|g| g.used[..INPUTS].fill(false));

        if step % (steps / 20).max(1) == 0 || step == steps {
            print!("{:3.0}%  {:.0}s  error", 100.0 * done, start.elapsed().as_secs_f64());
            for source in &sources {
                let name = source.name.rsplit('/').next().unwrap();
                print!("  {name} {:.5}", mean_error(&p, source, result, threads));
            }
            println!();
            save(out, &from_strips(&p));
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
        let mut p = to_strips(&initial());
        let positions: Vec<_> =
            FENS.iter().map(|f| Position::from_board(&f.parse().unwrap(), 9000, -1)).collect();
        let mut g = Gradient::new();
        pass(&p, &[&positions], 0.3, Some(&mut g));
        let g = g.sum;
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
                    pass(&p, &[&positions], 0.3, None)
                };
                let slope = (error(old + step) - error(old - step)) / (2.0 * step as f64);
                p[i] = old;
                assert!((slope - g[i] as f64).abs() < 0.02 * slope.abs() + 2e-4,
                        "parameter {i}: {slope} {}", g[i]);
            }
        }
    }

    //A slope in one king zone moves the same weight in the others half as far.
    #[test]
    fn zones_share_what_they_learn() {
        let (mut p, mut mean, mut square) =
            (zeros(PARAMETERS), zeros(PARAMETERS + SHARED), zeros(PARAMETERS + SHARED));
        let mut gradients = [Gradient::new(), Gradient::new()];
        let (zone, row, column) = (3, 700, STRIP + 5);
        let at = |zone: usize, row: usize| (INPUTS + 1 + zone * 768 + row) * STRIP + column - STRIP;
        gradients[1].sum[at(zone, row)] = -2.0;
        gradients[1].used[zone * 768 + row] = true;
        gradients[0].sum[B3] = 1.0;
        let adam = Adam { rate: 0.01, unbias: [10.0, 1000.0], batch: 1.0 };
        update(&adam, &mut p, &mut mean, &mut square, &mut gradients);
        for other in 0..ZONES {
            let expected = if other == zone { 0.02 } else { 0.01 };
            assert!((p[at(other, row)] - expected).abs() < 1e-6, "zone {other}");
        }
        assert!((p[B3] + 0.01).abs() < 1e-6);
        assert_eq!(p.iter().filter(|&&x| x != 0.0).count(), ZONES + 1);
        assert!(gradients.iter().all(|g| g.sum.iter().all(|&x| x == 0.0)));
    }

    //The engine's integers come out within a few centipawns of the trainer's floats.
    #[test]
    fn integers_match_floats() {
        let p = initial();
        let strips = to_strips(&p);
        assert!(p == from_strips(&strips) && p[..] != strips[..]);
        let path = std::env::temp_dir().join(format!("deep-train-test-{}", std::process::id()));
        let path = path.to_str().unwrap();
        weights::write(path, &p);
        let net = weights::read(path);
        std::fs::remove_file(path).unwrap();
        for fen in FENS {
            let board: cozy_chess::Board = fen.parse().unwrap();
            let position = Position::from_board(&board, 0, 0);
            //with a target of a half, the error gives the chance away
            let miss = pass(&strips, &[&[position]], 0.0, None).sqrt();
            let logit = ((0.5 + miss) / (0.5 - miss)).ln();
            let centipawns = net.eval(&net.root(&board), &board).abs() as f64;
            assert!((centipawns - logit * 121.2).abs() < 4.0, "{fen}: {centipawns} {logit}");
        }
    }
}
