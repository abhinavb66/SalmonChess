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

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use cozy_chess::{BitBoard, Board, Color, Move, Piece, Square};

use crate::ab::Evaluator;
use crate::deep::Large;
use crate::uci;

pub const ZONES: usize = 8;
//Zones of the king by rank from its own side, and file from e to h.
const ZONE_OF: [[usize; 4]; 8] = [
    [0, 1, 2, 3], [4, 4, 5, 5], [6; 4], [6; 4], [7; 4], [7; 4], [7; 4], [7; 4],
];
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
pub fn zone(square: usize) -> usize {
    ZONE_OF[square / 8][square % 8 - 4]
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

#[repr(align(64))]
struct Shorts([i16; 2 * FIRST]);

//The first layer's weights for four pairs: [to][from].
#[derive(Clone, Copy)]
#[repr(align(64))]
struct Group([i8; 4 * FIRST]);

#[derive(Clone, Copy)]
#[repr(align(64))]
struct Lanes<const N: usize>([i32; N]);

//The second layer's weights for two values: [to][from].
#[derive(Clone, Copy)]
#[repr(align(64))]
struct Pair([i16; 2 * SECOND]);

//The layers after the sums, for one number of men.
struct Layers {
    first: Vec<Group>,
    first_bias: Lanes<FIRST>,
    second: [Pair; FIRST],
    second_bias: Lanes<SECOND>,
    last: Lanes<SECOND>,
    last_bias: i32,
}

pub struct ValueNet {
    inputs: Large<Row>,
    bias: Row,
    layers: Vec<Layers>,
    level: Level,
    id: u64,                            //tells the cache whose sums it holds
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

#[inline(always)]
fn change(inputs: &[Row], sums: &mut Row, add: &[u16], sub: &[u16]) {
    //in pieces that fit the registers
    for (n, sums) in sums.0.chunks_exact_mut(256).enumerate() {
        let mut kept: [i16; 256] = (&*sums).try_into().unwrap();
        for &row in add {
            let row = &inputs[row as usize].0[256 * n..][..256];
            (0..256).for_each(|i| kept[i] = kept[i].wrapping_add(row[i]));
        }
        for &row in sub {
            let row = &inputs[row as usize].0[256 * n..][..256];
            (0..256).for_each(|i| kept[i] = kept[i].wrapping_sub(row[i]));
        }
        sums.copy_from_slice(&kept);
    }
}

//Up to 32 rows of the inputs.
#[derive(Default)]
struct Men {
    rows: [u16; 32],
    len: usize,
}

impl Men {
    fn push(&mut self, row: usize) {
        self.rows[self.len] = row as u16;
        self.len += 1;
    }

    fn list(&self) -> &[u16] {
        &self.rows[..self.len]
    }
}

//A board and one side's sums for it.
#[derive(Clone)]
struct Seen {
    sums: Row,
    men: [[BitBoard; 6]; 2],
}

//The last board seen for each zone and half of the king and each view, for one network.
struct Cache {
    net: u64,
    seen: Vec<Seen>,
}

thread_local! {
    static CACHE: RefCell<Cache> = const { RefCell::new(Cache { net: 0, seen: Vec::new() }) };
}

static NETS: AtomicU64 = AtomicU64::new(0);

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

//What the second layer gets: the first's sums, held between 0 and 1, then their squares.
#[inline(always)]
fn activate(first: &Lanes<FIRST>) -> Shorts {
    let mut to = Shorts([0; 2 * FIRST]);
    for i in 0..FIRST {
        let x = first.0[i].clamp(-UNIT, UNIT);
        to.0[i] = x.max(0) as i16;
        to.0[FIRST + i] = ((x * x) >> 13) as i16;
    }
    to
}

//The layers after the first. Products fit 32 bits: 32 * 8128 * 4096 and the bias.
fn later_layers(first: &Lanes<FIRST>, layers: &Layers) -> i64 {
    let from = activate(first);
    let mut to = layers.second_bias;
    for (x, w) in from.0.chunks_exact(2).zip(&layers.second) {
        for (to, w) in to.0.iter_mut().zip(w.0.chunks_exact(2)) {
            *to += x[0] as i32 * w[0] as i32 + x[1] as i32 * w[1] as i32;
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
    pub unsafe fn change_avx2(inputs: &[Row], sums: &mut Row, add: &[u16], sub: &[u16]) {
        change(inputs, sums, add, sub)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")]
    pub unsafe fn change_avx512(inputs: &[Row], sums: &mut Row, add: &[u16], sub: &[u16]) {
        change(inputs, sums, add, sub)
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

        let from = activate(&first);
        let mut to: [__m256i; 4] = std::mem::transmute(layers.second_bias);
        for (i, w) in layers.second.iter().enumerate() {
            let x = _mm256_set1_epi32(*(from.0.as_ptr() as *const i32).add(i));
            for (j, to) in to.iter_mut().enumerate() {
                let w = _mm256_load_si256((w.0.as_ptr() as *const __m256i).add(j));
                *to = _mm256_add_epi32(*to, _mm256_madd_epi16(x, w));
            }
        }
        let (zero, unit) = (_mm256_setzero_si256(), _mm256_set1_epi32(UNIT));
        let mut total = zero;
        for (j, to) in to.into_iter().enumerate() {
            let x = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(to, 9), zero), unit);
            let w = _mm256_load_si256((layers.last.0.as_ptr() as *const __m256i).add(j));
            total = _mm256_add_epi32(total, _mm256_mullo_epi32(x, w));
        }
        let lanes: [i32; 8] = std::mem::transmute(total);
        (lanes.iter().sum::<i32>() + layers.last_bias) as i64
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

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,popcnt")]
    pub unsafe fn eval_avx512(own: &Row, other: &Row, layers: &Layers) -> i64 {
        let mut pairs = Bytes([0; SUMS]);
        pair_avx512(own, pairs.0.as_mut_ptr());
        pair_avx512(other, pairs.0.as_mut_ptr().add(HALF));
        let from = pairs.0.as_ptr() as *const i32;
        let (mut list, mut count) = ([0i32; GROUPS + 16], 0);
        let mut numbers = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        for start in (0..GROUPS).step_by(16) {
            let sixteen = _mm512_load_si512(from.add(start) as *const __m512i);
            let filled = _mm512_test_epi32_mask(sixteen, sixteen);
            let found = _mm512_maskz_compress_epi32(filled, numbers);
            _mm512_storeu_si512(list.as_mut_ptr().add(count) as *mut __m512i, found);
            count += filled.count_ones() as usize;
            numbers = _mm512_add_epi32(numbers, _mm512_set1_epi32(16));
        }
        //Four sums that take turns, as each addition takes several cycles.
        let (mut a, mut b) = (_mm512_load_si512(layers.first_bias.0.as_ptr() as *const __m512i), _mm512_setzero_si512());
        let (mut c, mut d) = (b, b);
        let add = |to: __m512i, i: i32| {
            let x = _mm512_set1_epi32(*from.add(i as usize));
            let w = layers.first.get_unchecked(i as usize).0.as_ptr() as *const __m512i;
            _mm512_dpbusd_epi32(to, x, _mm512_load_si512(w))
        };
        let (fours, rest) = list[..count].as_chunks::<4>();
        for four in fours {
            (a, b) = (add(a, four[0]), add(b, four[1]));
            (c, d) = (add(c, four[2]), add(d, four[3]));
        }
        for &i in rest {
            a = add(a, i);
        }
        let first = _mm512_add_epi32(_mm512_add_epi32(a, b), _mm512_add_epi32(c, d));
        let (zero, unit) = (_mm512_setzero_si512(), _mm512_set1_epi32(UNIT));
        let first = _mm512_min_epi32(_mm512_max_epi32(first, _mm512_set1_epi32(-UNIT)), unit);
        let square = _mm512_srli_epi32(_mm512_mullo_epi32(first, first), 13);
        let mut from = Shorts([0; 2 * FIRST]);
        let p = from.0.as_mut_ptr() as *mut __m256i;
        _mm256_store_si256(p, _mm512_cvtepi32_epi16(_mm512_max_epi32(first, zero)));
        _mm256_store_si256(p.add(1), _mm512_cvtepi32_epi16(square));

        //Two pairs of sums that take turns.
        let bias = layers.second_bias.0.as_ptr() as *const __m512i;
        let mut to = [[_mm512_load_si512(bias), _mm512_load_si512(bias.add(1))], [zero; 2]];
        for i in 0..FIRST {
            let x = _mm512_set1_epi32(*(from.0.as_ptr() as *const i32).add(i));
            let w = layers.second.get_unchecked(i).0.as_ptr() as *const __m512i;
            for j in 0..2 {
                to[i % 2][j] = _mm512_dpwssd_epi32(to[i % 2][j], x, _mm512_load_si512(w.add(j)));
            }
        }
        let mut total = zero;
        for j in 0..2 {
            let x = _mm512_srai_epi32(_mm512_add_epi32(to[0][j], to[1][j]), 9);
            let x = _mm512_min_epi32(_mm512_max_epi32(x, zero), unit);
            let w = _mm512_load_si512((layers.last.0.as_ptr() as *const __m512i).add(j));
            total = _mm512_add_epi32(total, _mm512_mullo_epi32(x, w));
        }
        (_mm512_reduce_add_epi32(total) + layers.last_bias) as i64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    //Random weights as large as allowed: every instruction set gives the same score.
    #[test]
    fn instruction_sets_agree() {
        let mut state = 7u64;
        let mut random = |limit: i32| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) as i32 % (2 * limit + 1)) - limit
        };
        let mut bytes = Vec::new();
        let mut write = |n: usize, limit: i32, size: usize| {
            (0..n).for_each(|_| bytes.extend(&random(limit).to_le_bytes()[..size]));
        };
        write(INPUTS * SUMS, 60, 2);
        write(SUMS, 200, 2);
        write(OUTPUTS * FIRST * SUMS, 127, 1);
        write(OUTPUTS * FIRST, 9000, 4);
        write(OUTPUTS * SECOND * 2 * FIRST, 4096, 2);
        write(OUTPUTS * SECOND, 1 << 26, 4);
        write(OUTPUTS * SECOND, 4096, 2);
        write(OUTPUTS, 1 << 26, 4);
        let mut net = ValueNet::from_bytes(&bytes, true).unwrap();
        let best = level();
        for fen in ["r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1"] {
            let mut board: Board = fen.parse().unwrap();
            let mut sums = net.root(&board);
            for turn in 0..200 {
                let moves = uci::legal_moves(&board);
                if moves.is_empty() {
                    break;
                }
                let mv = moves[(turn * 7919 + 13) % moves.len()];
                let before = board.clone();
                board.play_unchecked(mv);
                let scores = [Level::Portable, Level::Avx2, Level::Avx512].map(|level| {
                    net.level = if level <= best { level } else { Level::Portable };
                    let next = net.child(&sums, &before, mv, &board);
                    let score = net.eval(&next, &board);
                    net.id = NETS.fetch_add(1, Relaxed) + 1;    //an empty cache
                    assert_eq!(score, net.eval(&net.root(&board), &board));
                    (score, next)
                });
                assert!(scores.iter().all(|s| s.0 == scores[0].0), "{:?}", scores.each_ref().map(|s| s.0));
                sums = scores[2].1.clone();
            }
        }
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
        //Safety: there are some, and a Row of zeros is valid.
        let mut inputs = unsafe { Large::zeros(INPUTS) };
        inputs.fill_with(|| r.row());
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
                    let weight = |j| second[k][j / 2 * 2 * FIRST + 2 * i + j % 2] as i16;
                    Pair(std::array::from_fn(weight))
                }),
                second_bias: second_bias[k],
                last: last[k],
                last_bias: last_bias[k],
            })
            .collect();
        let level = if portable { Level::Portable } else { level() };
        Ok(ValueNet { inputs, bias, layers, level, id: NETS.fetch_add(1, Relaxed) + 1 })
    }

    //The sums of a whole board, from those of the last board seen with the king in the
    //same zone and half: usually only a few men differ.
    fn fresh(&self, view: Color, board: &Board, to: &mut Row) {
        let king = board.king(view);
        let (flip, zone) = (flip(view, king), zone_of(view, king));
        CACHE.with_borrow_mut(|cache| {
            if cache.net != self.id {
                cache.net = self.id;
                cache.seen.clear();
                cache.seen.resize(4 * ZONES, Seen { sums: self.bias, men: [[BitBoard::EMPTY; 6]; 2] });
            }
            let seen = &mut cache.seen[4 * zone + 2 * (flip % 8 != 0) as usize + view as usize];
            let (mut add, mut sub) = (Men::default(), Men::default());
            for color in Color::ALL {
                for piece in Piece::ALL {
                    let now = board.colored_pieces(color, piece);
                    let was = std::mem::replace(&mut seen.men[color as usize][piece as usize], now);
                    let row = |square: Square| input(view, flip, zone, (color, piece, square as usize));
                    (now & !was).into_iter().for_each(|square| add.push(row(square)));
                    (was & !now).into_iter().for_each(|square| sub.push(row(square)));
                }
            }
            self.change(&mut seen.sums, add.list(), sub.list());
            *to = seen.sums;
        });
    }

    fn change(&self, sums: &mut Row, add: &[u16], sub: &[u16]) {
        match self.level {
            #[cfg(target_arch = "x86_64")]
            Level::Avx512 => unsafe { x86::change_avx512(&self.inputs, sums, add, sub) },
            #[cfg(target_arch = "x86_64")]
            Level::Avx2 => unsafe { x86::change_avx2(&self.inputs, sums, add, sub) },
            _ => change(&self.inputs, sums, add, sub),
        }
    }
}

fn level() -> Level {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512dq")
            && is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("popcnt")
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
