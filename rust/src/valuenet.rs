//DeepSalmon's own network, a value head only, in whole numbers throughout.
//nnue/valuenet.py is the reference and gives exactly the same scores.
//
//  768 inputs per side, seen from that side with its king mirrored to files e-h
//    -> HIDDEN sums per side (weights x 255), clamped to 0..255 and squared
//    -> one of 8 outputs, by the number of pieces left (weights x 512)

use cozy_chess::{Board, Color, Move, Piece, Square};

use crate::ab::Evaluator;
use crate::uci;

pub const INPUTS: usize = 768;
pub const HIDDEN: usize = 512;
pub const OUTPUTS: usize = 8;
const ONE: i16 = 255;                   //an activation of 1
const UNIT: i64 = 255 * 255 * 256;      //an output of 1, which is 400 centipawns
const EVAL_LIMIT: i64 = 10_000;

#[derive(Clone, Copy)]
#[repr(align(64))]
struct Row([i16; HIDDEN]);

//Indexed [White's view, Black's view].
#[derive(Clone)]
pub struct Sums([Row; 2]);

pub struct ValueNet {
    inputs: Vec<Row>,
    bias: Row,
    outputs: Vec<[Row; 2]>,             //[own, other] for each output
    output_bias: Vec<i64>,              //x UNIT
    avx2: bool,
}

type Man = (Color, Piece, usize);

//What to xor a square with to see it from `view`'s side.
#[inline(always)]
fn flip(view: Color, king: Square) -> usize {
    let flip = if view == Color::White { 0 } else { 56 };
    if (king as usize ^ flip) % 8 < 4 { flip ^ 7 } else { flip }
}

#[inline(always)]
fn input(view: Color, flip: usize, (color, piece, square): Man) -> usize {
    (color != view) as usize * 384 + piece as usize * 64 + (square ^ flip)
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
            for i in 0..HIDDEN {
                to.0[i] = from.0[i].wrapping_add(a.0[i]).wrapping_sub(s.0[i]);
            }
        }
        ([a], [s, t]) => {
            for i in 0..HIDDEN {
                let kept = from.0[i].wrapping_sub(s.0[i]).wrapping_sub(t.0[i]);
                to.0[i] = kept.wrapping_add(a.0[i]);
            }
        }
        ([a, b], [s, t]) => {
            for i in 0..HIDDEN {
                let kept = from.0[i].wrapping_sub(s.0[i]).wrapping_sub(t.0[i]);
                to.0[i] = kept.wrapping_add(a.0[i]).wrapping_add(b.0[i]);
            }
        }
        _ => unreachable!("a move adds one or two pieces and removes as many or one more"),
    }
}

//The sum of w * x * x / 2, with x the clamped sums. Halving makes x * x fit 16 bits.
fn half(sums: &Row, weights: &Row) -> i64 {
    let mut total = 0;
    for (&sum, &w) in sums.0.iter().zip(&weights.0) {
        let x = sum.clamp(0, ONE) as i32;
        total += ((x * x >> 1) * w as i32) as i64;
    }
    total
}

//The same in 32-bit lanes. A round adds at most 2 * 32512 * 1014 to a lane, so 32
//rounds fit before widening.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn half_avx2(sums: &Row, weights: &Row) -> i64 {
    use std::arch::x86_64::*;
    let (zero, one) = (_mm256_setzero_si256(), _mm256_set1_epi16(ONE));
    let mut total = _mm256_setzero_si256();
    for start in (0..HIDDEN).step_by(32 * 16) {
        let mut lanes = _mm256_setzero_si256();
        for i in (start..HIDDEN.min(start + 32 * 16)).step_by(16) {
            let x = _mm256_load_si256(sums.0.as_ptr().add(i) as *const __m256i);
            let w = _mm256_load_si256(weights.0.as_ptr().add(i) as *const __m256i);
            let x = _mm256_min_epi16(_mm256_max_epi16(x, zero), one);
            let square = _mm256_srli_epi16(_mm256_mullo_epi16(x, x), 1);
            lanes = _mm256_add_epi32(lanes, _mm256_madd_epi16(square, w));
        }
        total = _mm256_add_epi64(total, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(lanes)));
        total = _mm256_add_epi64(total, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(lanes, 1)));
    }
    let mut parts = [0i64; 4];
    _mm256_storeu_si256(parts.as_mut_ptr() as *mut __m256i, total);
    parts.iter().sum()
}

//The same code compiled for AVX2, which the build doesn't assume.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn update_avx2(from: &Row, add: &[&Row], sub: &[&Row], to: &mut Row) {
    update(from, add, sub, to)
}

impl ValueNet {
    //Weights in the order inputs [768, HIDDEN], bias [HIDDEN], outputs [8, 2 * HIDDEN],
    //output_bias [8]. None if they have other sizes or are too large for the
    //arithmetic here. `portable` leaves out the AVX2 code.
    pub fn new(
        inputs: &[i16], bias: &[i16], outputs: &[i16], output_bias: &[i64], portable: bool,
    ) -> Option<ValueNet> {
        let sizes = [inputs.len(), bias.len(), outputs.len(), output_bias.len()];
        if sizes != [INPUTS * HIDDEN, HIDDEN, OUTPUTS * 2 * HIDDEN, OUTPUTS] {
            return None;
        }
        //So that 32 pieces and the bias stay within 16 bits; for the outputs see
        //half_avx2.
        let small = |values: &[i16], limit: i16| values.iter().all(|v| (-limit..=limit).contains(v));
        if !small(inputs, 960) || !small(bias, 960) || !small(outputs, 1014) {
            return None;
        }
        let row = |values: &[i16]| Row(values.try_into().unwrap());
        #[cfg(target_arch = "x86_64")]
        let avx2 = !portable && is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2 = false;
        Some(ValueNet {
            inputs: inputs.chunks_exact(HIDDEN).map(row).collect(),
            bias: row(bias),
            outputs: outputs
                .chunks_exact(2 * HIDDEN)
                .map(|w| [row(&w[..HIDDEN]), row(&w[HIDDEN..])])
                .collect(),
            output_bias: output_bias.to_vec(),
            avx2,
        })
    }

    fn fresh(&self, view: Color, board: &Board, to: &mut Row) {
        *to = self.bias;
        let flip = flip(view, board.king(view));
        for color in Color::ALL {
            for piece in Piece::ALL {
                for square in board.colored_pieces(color, piece) {
                    let row = &self.inputs[input(view, flip, (color, piece, square as usize))];
                    for i in 0..HIDDEN {
                        to.0[i] = to.0[i].wrapping_add(row.0[i]);
                    }
                }
            }
        }
    }

    fn half(&self, sums: &Row, weights: &Row) -> i64 {
        #[cfg(target_arch = "x86_64")]
        if self.avx2 {
            return unsafe { half_avx2(sums, weights) };
        }
        half(sums, weights)
    }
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
            let now = flip(view, after.king(view));
            if now != flip(view, before.king(view)) {
                self.fresh(view, after, to);        //the king changed halves
                continue;
            }
            let add = c.add.map(|man| &self.inputs[input(view, now, man)]);
            let sub = c.sub.map(|man| &self.inputs[input(view, now, man)]);
            #[cfg(target_arch = "x86_64")]
            if self.avx2 {
                unsafe { update_avx2(from, &add[..c.adds], &sub[..c.subs], to) };
                continue;
            }
            update(from, &add[..c.adds], &sub[..c.subs], to);
        }
    }

    fn eval(&self, sums: &Sums, board: &Board) -> i32 {
        let output = (board.occupied().len() as usize - 2) / 4;
        let side = board.side_to_move() as usize;
        let [own, other] = &self.outputs[output];
        let total = self.half(&sums.0[side], own) + self.half(&sums.0[1 - side], other);
        ((total + self.output_bias[output]) * 400 / UNIT).clamp(-EVAL_LIMIT, EVAL_LIMIT) as i32
    }
}
