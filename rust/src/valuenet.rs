//DeepSalmon's own network, a value head only, in whole numbers throughout.
//nnue/valuenet.py is the reference and gives exactly the same scores.
//
//  768 inputs per side for each zone its king can be in, seen from that side with its
//  king mirrored to files e-h
//    -> SUMS per side (weights x 255), clamped to 0..255; the first half times the
//       second gives SUMS / 2 values of 0..127 per side
//    -> FIRST (weights x 64), clamped, and their squares
//    -> SECOND (weights x 512), clamped
//    -> 1 (weights x 512)
//  The layers after the sums have 8 sets of weights, chosen by the number of men left.

use cozy_chess::{Board, Color, Move, Piece, Square};

use crate::ab::Evaluator;
use crate::uci;

pub const ZONES: usize = 1;
pub const INPUTS: usize = 768 * ZONES;
pub const SUMS: usize = 1024;
pub const FIRST: usize = 16;
pub const SECOND: usize = 32;
pub const OUTPUTS: usize = 8;
const HALF: usize = SUMS / 2;
const GROUPS: usize = SUMS / 4;         //of four pairs, multiplied together
const ONE: i16 = 255;                   //an activation of 1 in the sums
const UNIT: i32 = 8128;                 //and in the later layers: 255 * 255 / 512 * 64
const EVAL_LIMIT: i64 = 10_000;
//Centipawns to an output of 1, x 10. The output is the logit of the expected result.
const CENTIPAWNS: i64 = 1212;

//The zone of a king on `square`, seen from its side and mirrored to files e-h.
#[inline(always)]
pub fn zone(_square: usize) -> usize {
    0
}

#[derive(Clone, Copy)]
#[repr(align(64))]
struct Row([i16; SUMS]);

//Indexed [White's view, Black's view].
#[derive(Clone)]
pub struct Sums([Row; 2]);

#[derive(Clone, Copy)]
#[repr(align(64))]
struct Bytes([u8; SUMS]);

//The first layer's weights for four pairs: [to][from].
#[derive(Clone, Copy)]
#[repr(align(64))]
struct Group([i8; 4 * FIRST]);

#[derive(Clone, Copy)]
#[repr(align(64))]
struct Lanes<const N: usize>([i32; N]);

//The layers after the sums, for one number of men. Weights are [from][to].
struct Layers {
    first: Vec<Group>,
    first_bias: Lanes<FIRST>,
    second: [Lanes<SECOND>; 2 * FIRST],
    second_bias: Lanes<SECOND>,
    last: Lanes<SECOND>,
    last_bias: i32,
}

pub struct ValueNet {
    inputs: Vec<Row>,
    bias: Row,
    layers: Vec<Layers>,
    level: Level,
}

#[derive(Clone, Copy, PartialEq, PartialOrd)]
enum Level {
    Portable,
    Avx2,
    Avx512,
}

type Man = (Color, Piece, usize);

//What to xor a square with to see it from `view`'s side.
#[inline(always)]
fn flip(view: Color, king: Square) -> usize {
    let flip = if view == Color::White { 0 } else { 56 };
    if (king as usize ^ flip) % 8 < 4 { flip ^ 7 } else { flip }
}

//The zone of `view`'s king.
#[inline(always)]
fn zone_of(view: Color, king: Square) -> usize {
    zone(king as usize ^ flip(view, king))
}

#[inline(always)]
fn input(view: Color, flip: usize, zone: usize, (color, piece, square): Man) -> usize {
    zone * 768 + (color != view) as usize * 384 + piece as usize * 64 + (square ^ flip)
}

//What a move adds to and takes off the board, castling included.
struct Changes {
    add: [Man; 2],
    sub: [Man; 2],
    adds: usize,
    subs: usize,
}

fn changes(before: &Board, mv: Move) -> Changes {
    let side = before.side_to_move();
    let (from, to) = (mv.from as usize, mv.to as usize);
    let piece = before.piece_on(mv.from).unwrap();
    if uci::is_castling(before, mv) {
        let (rank, short) = (from - from % 8, to > from);
        return Changes {
            add: [
                (side, Piece::King, rank + if short { 6 } else { 2 }),
                (side, Piece::Rook, rank + if short { 5 } else { 3 }),
            ],
            sub: [(side, Piece::King, from), (side, Piece::Rook, to)],
            adds: 2,
            subs: 2,
        };
    }
    let arrived = (side, mv.promotion.unwrap_or(piece), to);
    let left = (side, piece, from);
    let taken = match before.piece_on(mv.to) {
        Some(victim) => Some((!side, victim, to)),
        //en passant
        None if piece == Piece::Pawn && from % 8 != to % 8 => {
            Some((!side, Piece::Pawn, from - from % 8 + to % 8))
        }
        None => None,
    };
    Changes {
        add: [arrived; 2],
        sub: [left, taken.unwrap_or(left)],
        adds: 1,
        subs: 1 + taken.is_some() as usize,
    }
}

#[inline(always)]
fn update(from: &Row, add: &[&Row], sub: &[&Row], to: &mut Row) {
    match (add, sub) {
        ([a], [s]) => {
            for i in 0..SUMS {
                to.0[i] = from.0[i].wrapping_add(a.0[i]).wrapping_sub(s.0[i]);
            }
        }
        ([a], [s, t]) => {
            for i in 0..SUMS {
                let kept = from.0[i].wrapping_sub(s.0[i]).wrapping_sub(t.0[i]);
                to.0[i] = kept.wrapping_add(a.0[i]);
            }
        }
        ([a, b], [s, t]) => {
            for i in 0..SUMS {
                let kept = from.0[i].wrapping_sub(s.0[i]).wrapping_sub(t.0[i]);
                to.0[i] = kept.wrapping_add(a.0[i]).wrapping_add(b.0[i]);
            }
        }
        _ => unreachable!("a move adds one or two pieces and removes as many or one more"),
    }
}

//The first half of the clamped sums times the second.
#[inline(always)]
fn pair(sums: &Row, to: &mut [u8]) {
    let (a, b) = sums.0.split_at(HALF);
    for ((to, a), b) in to.iter_mut().zip(a).zip(b) {
        *to = ((a.clamp(&0, &ONE).cast_unsigned() * b.clamp(&0, &ONE).cast_unsigned()) >> 9) as u8;
    }
}

fn first_layer(pairs: &Bytes, layers: &Layers) -> Lanes<FIRST> {
    let mut to = layers.first_bias;
    for (group, from) in layers.first.iter().zip(pairs.0.chunks_exact(4)) {
        for (to, w) in to.0.iter_mut().zip(group.0.chunks_exact(4)) {
            *to += (0..4).map(|i| from[i] as i32 * w[i] as i32).sum::<i32>();
        }
    }
    to
}

//The layers after the first. Products fit 32 bits: 32 * 8128 * 4095 and the bias.
#[inline(always)]
fn later_layers(first: &Lanes<FIRST>, layers: &Layers) -> i64 {
    let mut from = Lanes([0i32; 2 * FIRST]);
    for i in 0..FIRST {
        from.0[i] = first.0[i].clamp(0, UNIT);
        let x = first.0[i].clamp(-UNIT, UNIT);
        from.0[FIRST + i] = (x * x) >> 13;
    }
    let mut to = layers.second_bias;
    for (x, w) in from.0.iter().zip(&layers.second) {
        for i in 0..SECOND {
            to.0[i] += x * w.0[i];
        }
    }
    let mut total = layers.last_bias;
    for i in 0..SECOND {
        total += (to.0[i] >> 9).clamp(0, UNIT) * layers.last.0[i];
    }
    total as i64
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::*;

    //The same code compiled for each instruction set, which the build doesn't assume.
    #[target_feature(enable = "avx2")]
    pub unsafe fn update_avx2(from: &Row, add: &[&Row], sub: &[&Row], to: &mut Row) {
        update(from, add, sub, to)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")]
    pub unsafe fn update_avx512(from: &Row, add: &[&Row], sub: &[&Row], to: &mut Row) {
        update(from, add, sub, to)
    }

    #[target_feature(enable = "avx2")]
    unsafe fn pair_avx2(sums: &Row, to: *mut u8) {
        let (zero, one) = (_mm256_setzero_si256(), _mm256_set1_epi16(ONE));
        let product = |i: usize| {
            let load = |at| _mm256_load_si256(sums.0.as_ptr().add(at) as *const __m256i);
            let clamp = |x| _mm256_min_epi16(_mm256_max_epi16(x, zero), one);
            _mm256_srli_epi16(_mm256_mullo_epi16(clamp(load(i)), clamp(load(HALF + i))), 9)
        };
        for i in (0..HALF).step_by(32) {
            let mixed = _mm256_packus_epi16(product(i), product(i + 16));
            _mm256_store_si256(to.add(i) as *mut __m256i, _mm256_permute4x64_epi64(mixed, 0b11011000));
        }
    }

    //Most pairs are 0, so the first layer goes through the groups that aren't.
    #[target_feature(enable = "avx2,bmi1")]
    pub unsafe fn eval_avx2(own: &Row, other: &Row, layers: &Layers) -> i64 {
        let mut pairs = Bytes([0; SUMS]);
        pair_avx2(own, pairs.0.as_mut_ptr());
        pair_avx2(other, pairs.0.as_mut_ptr().add(HALF));
        let bias = layers.first_bias.0.as_ptr() as *const __m256i;
        let (mut low, mut high) = (_mm256_load_si256(bias), _mm256_load_si256(bias.add(1)));
        let ones = _mm256_set1_epi16(1);
        let from = pairs.0.as_ptr() as *const i32;
        for start in (0..GROUPS).step_by(8) {
            let eight = _mm256_load_si256(from.add(start) as *const __m256i);
            let empty = _mm256_cmpeq_epi32(eight, _mm256_setzero_si256());
            let mut left = !_mm256_movemask_ps(_mm256_castsi256_ps(empty)) as u32 & 255;
            while left != 0 {
                let i = start + left.trailing_zeros() as usize;
                left &= left - 1;
                let x = _mm256_set1_epi32(*from.add(i));
                let w = layers.first.get_unchecked(i).0.as_ptr() as *const __m256i;
                let product = |w| _mm256_madd_epi16(_mm256_maddubs_epi16(x, w), ones);
                low = _mm256_add_epi32(low, product(_mm256_load_si256(w)));
                high = _mm256_add_epi32(high, product(_mm256_load_si256(w.add(1))));
            }
        }
        let mut first = Lanes([0; FIRST]);
        _mm256_store_si256(first.0.as_mut_ptr() as *mut __m256i, low);
        _mm256_store_si256((first.0.as_mut_ptr() as *mut __m256i).add(1), high);
        later_layers(&first, layers)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")]
    unsafe fn pair_avx512(sums: &Row, to: *mut u8) {
        let (zero, one) = (_mm512_setzero_si512(), _mm512_set1_epi16(ONE));
        for i in (0..HALF).step_by(32) {
            let load = |at| _mm512_load_si512(sums.0.as_ptr().add(at) as *const __m512i);
            let clamp = |x| _mm512_min_epi16(_mm512_max_epi16(x, zero), one);
            let product = _mm512_mullo_epi16(clamp(load(i)), clamp(load(HALF + i)));
            let bytes = _mm512_cvtepi16_epi8(_mm512_srli_epi16(product, 9));
            _mm256_store_si256(to.add(i) as *mut __m256i, bytes);
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,bmi1")]
    pub unsafe fn eval_avx512(own: &Row, other: &Row, layers: &Layers) -> i64 {
        let mut pairs = Bytes([0; SUMS]);
        pair_avx512(own, pairs.0.as_mut_ptr());
        pair_avx512(other, pairs.0.as_mut_ptr().add(HALF));
        let from = pairs.0.as_ptr() as *const i32;
        //Two sums that take turns, as each addition takes several cycles.
        let mut to = [_mm512_load_si512(layers.first_bias.0.as_ptr() as *const __m512i),
                      _mm512_setzero_si512()];
        let mut turn = 0;
        for start in (0..GROUPS).step_by(16) {
            let sixteen = _mm512_load_si512(from.add(start) as *const __m512i);
            let mut left = _mm512_test_epi32_mask(sixteen, sixteen) as u32;
            while left != 0 {
                let i = start + left.trailing_zeros() as usize;
                left &= left - 1;
                let x = _mm512_set1_epi32(*from.add(i));
                let w = _mm512_load_si512(layers.first.get_unchecked(i).0.as_ptr() as *const __m512i);
                to[turn] = _mm512_dpbusd_epi32(to[turn], x, w);
                turn ^= 1;
            }
        }
        let mut first = Lanes([0; FIRST]);
        _mm512_store_si512(first.0.as_mut_ptr() as *mut __m512i, _mm512_add_epi32(to[0], to[1]));
        later_layers(&first, layers)
    }
}

//Reads little-endian numbers off the front of a file.
struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn take(&mut self, size: usize) -> i32 {
        let (first, rest) = self.0.split_at(size);
        self.0 = rest;
        let sign = if first[size - 1] >= 128 { 255 } else { 0 };
        let mut bytes = [sign; 4];
        bytes[..size].copy_from_slice(first);
        i32::from_le_bytes(bytes)
    }

    fn list<const N: usize>(&mut self, size: usize) -> [i32; N] {
        std::array::from_fn(|_| self.take(size))
    }

    fn row(&mut self) -> Row {
        Row(self.list(2).map(|x| x as i16))
    }
}

const SIZE: usize = 2 * (INPUTS + 1) * SUMS
    + OUTPUTS * (FIRST * SUMS + 4 * FIRST + 2 * SECOND * 2 * FIRST + 4 * SECOND + 2 * SECOND + 4);

impl ValueNet {
    //Weights in the order: inputs i16 [INPUTS, SUMS], bias i16 [SUMS], first i8 [8, FIRST,
    //SUMS], its bias i32 [8, FIRST], second i16 [8, SECOND, 2 * FIRST], its bias i32 [8,
    //SECOND], last i16 [8, SECOND], its bias i32 [8]. `portable` leaves out the code for
    //newer processors.
    pub fn from_bytes(bytes: &[u8], portable: bool) -> Result<ValueNet, String> {
        if bytes.len() != SIZE {
            return Err(format!("{} bytes of weights instead of {SIZE}", bytes.len()));
        }
        let mut r = Reader(bytes);
        let inputs: Vec<Row> = (0..INPUTS).map(|_| r.row()).collect();
        let bias = r.row();
        let first: Vec<Vec<i8>> = (0..OUTPUTS)
            .map(|_| (0..FIRST * SUMS).map(|_| r.take(1) as i8).collect())
            .collect();
        let first_bias: Vec<_> = (0..OUTPUTS).map(|_| Lanes(r.list(4))).collect();
        let second: Vec<Vec<i32>> = (0..OUTPUTS)
            .map(|_| (0..SECOND * 2 * FIRST).map(|_| r.take(2)).collect())
            .collect();
        let second_bias: Vec<_> = (0..OUTPUTS).map(|_| Lanes(r.list(4))).collect();
        let last: Vec<_> = (0..OUTPUTS).map(|_| Lanes(r.list(2))).collect();
        let last_bias: [i32; OUTPUTS] = r.list(4);

        //So that 32 men and the bias stay within 16 bits, and the layers within 32.
        let small = |row: &Row| row.0.iter().all(|w| w.unsigned_abs() <= 960);
        let bounded = |list: &[i32], limit: u32| list.iter().all(|w| w.unsigned_abs() <= limit);
        if !inputs.iter().all(small) || !small(&bias)
            || !second.iter().all(|w| bounded(w, 4096)) || !last.iter().all(|w| bounded(&w.0, 4096))
            || !first_bias.iter().all(|b| bounded(&b.0, 1 << 26))
            || !second_bias.iter().all(|b| bounded(&b.0, 1 << 26)) || !bounded(&last_bias, 1 << 26)
        {
            return Err("weights too large for the arithmetic".to_string());
        }
        let layers = (0..OUTPUTS)
            .map(|k| Layers {
                first: (0..GROUPS)
                    .map(|g| Group(std::array::from_fn(|i| first[k][i / 4 * SUMS + 4 * g + i % 4])))
                    .collect(),
                first_bias: first_bias[k],
                second: std::array::from_fn(|i| {
                    Lanes(std::array::from_fn(|j| second[k][j * 2 * FIRST + i]))
                }),
                second_bias: second_bias[k],
                last: last[k],
                last_bias: last_bias[k],
            })
            .collect();
        Ok(ValueNet { inputs, bias, layers, level: if portable { Level::Portable } else { level() } })
    }

    fn fresh(&self, view: Color, board: &Board, to: &mut Row) {
        *to = self.bias;
        let king = board.king(view);
        let (flip, zone) = (flip(view, king), zone_of(view, king));
        for color in Color::ALL {
            for piece in Piece::ALL {
                for square in board.colored_pieces(color, piece) {
                    let row = &self.inputs[input(view, flip, zone, (color, piece, square as usize))];
                    for i in 0..SUMS {
                        to.0[i] = to.0[i].wrapping_add(row.0[i]);
                    }
                }
            }
        }
    }
}

fn level() -> Level {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512dq")
            && is_x86_feature_detected!("avx512vnni")
        {
            return Level::Avx512;
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("bmi1") {
            return Level::Avx2;
        }
    }
    Level::Portable
}

impl Evaluator for ValueNet {
    type State = Sums;

    fn root(&self, board: &Board) -> Sums {
        let mut sums = Sums([self.bias; 2]);
        for view in Color::ALL {
            self.fresh(view, board, &mut sums.0[view as usize]);
        }
        sums
    }

    fn child(&self, sums: &Sums, before: &Board, mv: Move, after: &Board) -> Sums {
        let mut next = sums.clone();
        self.advance(sums, before, mv, after, &mut next);
        next
    }

    fn advance(&self, sums: &Sums, before: &Board, mv: Move, after: &Board, next: &mut Sums) {
        let c = changes(before, mv);
        for view in Color::ALL {
            let (from, to) = (&sums.0[view as usize], &mut next.0[view as usize]);
            let (was, king) = (before.king(view), after.king(view));
            let (now, zone) = (flip(view, king), zone_of(view, king));
            if now != flip(view, was) || zone != zone_of(view, was) {
                self.fresh(view, after, to);        //the king changed halves or zones
                continue;
            }
            let add = c.add.map(|man| &self.inputs[input(view, now, zone, man)]);
            let sub = c.sub.map(|man| &self.inputs[input(view, now, zone, man)]);
            let (add, sub) = (&add[..c.adds], &sub[..c.subs]);
            match self.level {
                #[cfg(target_arch = "x86_64")]
                Level::Avx512 => unsafe { x86::update_avx512(from, add, sub, to) },
                #[cfg(target_arch = "x86_64")]
                Level::Avx2 => unsafe { x86::update_avx2(from, add, sub, to) },
                _ => update(from, add, sub, to),
            }
        }
    }

    fn eval(&self, sums: &Sums, board: &Board) -> i32 {
        let layers = &self.layers[(board.occupied().len() as usize - 2) / 4];
        let side = board.side_to_move() as usize;
        let (own, other) = (&sums.0[side], &sums.0[1 - side]);
        let total = match self.level {
            #[cfg(target_arch = "x86_64")]
            Level::Avx512 => unsafe { x86::eval_avx512(own, other, layers) },
            #[cfg(target_arch = "x86_64")]
            Level::Avx2 => unsafe { x86::eval_avx2(own, other, layers) },
            _ => {
                let mut pairs = Bytes([0; SUMS]);
                let (a, b) = pairs.0.split_at_mut(HALF);
                pair(own, a);
                pair(other, b);
                later_layers(&first_layer(&pairs, layers), layers)
            }
        };
        let centipawns = total * CENTIPAWNS / (10 * 512 * UNIT as i64);
        centipawns.clamp(-EVAL_LIMIT, EVAL_LIMIT) as i32
    }
}
