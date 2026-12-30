//SalmonNNUE's value head in integers, for DeepSalmon, which evaluates every
//position it searches. net.rs keeps its accumulator in f32; here it is i16 and
//updated for all of a move's changes at once, which let the search visit about 1.6
//times as many positions. Approximate like net.rs's int8 path, with the same
//quantized L1 weights but their average rounding error taken out, and with
//accumulator weights rounded to 1/(127 << shift).

use cozy_chess::{Board, Color, Move, Piece};

use crate::ab::Evaluator;
use crate::net::{feature_index, Net, ACC, CONCAT, FEATURES, L1};
use crate::uci;

#[derive(Clone, Copy)]
#[repr(align(64))]
pub struct Row([i16; ACC]);

//Per-perspective first-layer activations, indexed [White, Black].
#[derive(Clone)]
pub struct Sums([Row; 2]);

#[repr(align(64))]
struct Bytes<T>([T; CONCAT]);

pub struct FastNet {
    columns: Vec<Row>,          //one per feature
    bias: Row,
    shift: u32,                 //sums are activations x (127 << shift)
    l1: Vec<Bytes<i8>>,
    l1_scale: [f32; L1],
    l1_bias: [f32; L1],
    out: [f32; L1],
    out_bias: f64,
    avx2: bool,
}

//What a move adds to and takes off the board, castling included.
struct Changes {
    add: [(Color, Piece, usize); 2],
    sub: [(Color, Piece, usize); 2],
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
            Some((!side, Piece::Pawn, if side == Color::White { to - 8 } else { to + 8 }))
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
            for i in 0..ACC {
                to.0[i] = from.0[i].wrapping_add(a.0[i]).wrapping_sub(s.0[i]);
            }
        }
        ([a], [s, t]) => {
            for i in 0..ACC {
                let kept = from.0[i].wrapping_sub(s.0[i]).wrapping_sub(t.0[i]);
                to.0[i] = kept.wrapping_add(a.0[i]);
            }
        }
        ([a, b], [s, t]) => {
            for i in 0..ACC {
                let kept = from.0[i].wrapping_sub(s.0[i]).wrapping_sub(t.0[i]);
                to.0[i] = kept.wrapping_add(a.0[i]).wrapping_add(b.0[i]);
            }
        }
        _ => unreachable!("a move adds one or two pieces and removes as many or one more"),
    }
}

//Activations in 0..=127, which keeps the pairwise i16 sums below from saturating.
#[inline(always)]
fn activate(own: &Row, other: &Row, shift: u32) -> Bytes<u8> {
    let mut x = Bytes([0u8; CONCAT]);
    let round = (1i16 << shift) >> 1;
    for (half, row) in x.0.chunks_exact_mut(ACC).zip([own, other]) {
        for i in 0..ACC {
            half[i] = (row.0[i].saturating_add(round) >> shift).clamp(0, 127) as u8;
        }
    }
    x
}

fn dots(x: &Bytes<u8>, rows: &[Bytes<i8>]) -> [i32; L1] {
    let mut sums = [0i32; L1];
    for (sum, row) in sums.iter_mut().zip(rows) {
        *sum = x.0.iter().zip(&row.0).map(|(&x, &w)| x as i32 * w as i32).sum();
    }
    sums
}

//The same sums, four rows at a time.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dots_avx2(x: &Bytes<u8>, rows: &[Bytes<i8>]) -> [i32; L1] {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mut sums = [0i32; L1];
    for (sums, rows) in sums.chunks_exact_mut(4).zip(rows.chunks_exact(4)) {
        let mut acc = [_mm256_setzero_si256(); 4];
        for i in (0..CONCAT).step_by(32) {
            let xs = _mm256_load_si256(x.0.as_ptr().add(i) as *const __m256i);
            for (acc, row) in acc.iter_mut().zip(rows) {
                let ws = _mm256_load_si256(row.0.as_ptr().add(i) as *const __m256i);
                let pairs = _mm256_maddubs_epi16(xs, ws);
                *acc = _mm256_add_epi32(*acc, _mm256_madd_epi16(pairs, ones));
            }
        }
        let halves = _mm256_hadd_epi32(
            _mm256_hadd_epi32(acc[0], acc[1]),
            _mm256_hadd_epi32(acc[2], acc[3]),
        );
        let total = _mm_add_epi32(
            _mm256_castsi256_si128(halves),
            _mm256_extracti128_si256(halves, 1),
        );
        _mm_storeu_si128(sums.as_mut_ptr() as *mut __m128i, total);
    }
    sums
}

//The value from the hidden layer's sums, in eight independent lanes so that it can
//be vectorized.
#[inline(always)]
fn output(net: &FastNet, sums: &[i32; L1]) -> f32 {
    let mut lanes = [0f32; 8];
    for (j, (&sum, &weight)) in sums.iter().zip(&net.out).enumerate() {
        let hidden = net.l1_bias[j] + sum as f32 * net.l1_scale[j];
        lanes[j % 8] += hidden.clamp(0.0, 1.0) * weight;
    }
    lanes.iter().sum()
}

fn value(net: &FastNet, own: &Row, other: &Row) -> f32 {
    output(net, &dots(&activate(own, other, net.shift), &net.l1))
}

//The same code compiled for AVX2, which the build doesn't assume.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn update_avx2(from: &Row, add: &[&Row], sub: &[&Row], to: &mut Row) {
    update(from, add, sub, to)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn value_avx2(net: &FastNet, own: &Row, other: &Row) -> f32 {
    output(net, &dots_avx2(&activate(own, other, net.shift), &net.l1))
}

impl FastNet {
    //None if the net's weights are too large for 16-bit sums.
    pub fn new(net: &Net) -> Option<FastNet> {
        //No position has more than 32 pieces, so no sum exceeds a neuron's 32
        //largest weights.
        let mut largest = 0f32;
        for i in 0..ACC {
            let mut weights: Vec<f32> = (0..FEATURES).map(|f| net.ft_col(f)[i].abs()).collect();
            weights.sort_by(|a, b| b.total_cmp(a));
            largest = largest.max(weights[..32].iter().sum::<f32>() + net.ft_bias()[i].abs());
        }
        //Half a unit of rounding for each of the 33 terms.
        let fits = |shift: u32| largest * (127 << shift) as f32 + 17.0 < i16::MAX as f32;
        let shift = (0..=6).rev().find(|&s| fits(s))?;
        let unit = (127 << shift) as f32;
        let round = |weights: &[f32]| {
            let mut row = Row([0; ACC]);
            for (to, w) in row.0.iter_mut().zip(weights) {
                *to = (w * unit).round() as i16;
            }
            row
        };
        //Rounding an L1 row errs the same way for most positions, because about half
        //of every activation is there most of the time. The bias takes that out.
        let (l1, l1_scale) = net.quantized_l1();
        let mut l1_bias = [0f32; L1];
        for (j, bias) in l1_bias.iter_mut().enumerate() {
            let step = l1_scale[j] * 127.0;
            let exact: f32 = net.l1_rows()[j].iter().sum();
            let rounded: f32 = l1[j].iter().map(|&w| w as f32 * step).sum();
            *bias = net.l1_bias()[j] + 0.5 * (exact - rounded);
        }
        #[cfg(target_arch = "x86_64")]
        let avx2 = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2 = false;
        Some(FastNet {
            columns: (0..FEATURES).map(|f| round(net.ft_col(f))).collect(),
            bias: round(net.ft_bias()),
            shift,
            l1: l1.into_iter().map(Bytes).collect(),
            l1_scale: l1_scale.try_into().unwrap(),
            l1_bias,
            out: net.value_weights().try_into().unwrap(),
            out_bias: net.value_bias(),
            avx2,
        })
    }

    fn column(&self, view: Color, (color, piece, square): (Color, Piece, usize)) -> &Row {
        &self.columns[feature_index(view, color, piece, square)]
    }
}

impl Evaluator for FastNet {
    type State = Sums;

    fn root(&self, board: &Board) -> Sums {
        let mut sums = Sums([self.bias; 2]);
        for view in Color::ALL {
            let row = &mut sums.0[view as usize].0;
            for color in Color::ALL {
                for piece in Piece::ALL {
                    for square in board.colored_pieces(color, piece) {
                        let column = self.column(view, (color, piece, square as usize));
                        for i in 0..ACC {
                            row[i] = row[i].wrapping_add(column.0[i]);
                        }
                    }
                }
            }
        }
        sums
    }

    fn child(&self, sums: &Sums, before: &Board, mv: Move, after: &Board) -> Sums {
        let mut next = sums.clone();
        self.advance(sums, before, mv, after, &mut next);
        next
    }

    fn advance(&self, sums: &Sums, before: &Board, mv: Move, _after: &Board, next: &mut Sums) {
        let c = changes(before, mv);
        for view in Color::ALL {
            let add = c.add.map(|x| self.column(view, x));
            let sub = c.sub.map(|x| self.column(view, x));
            let (from, to) = (&sums.0[view as usize], &mut next.0[view as usize]);
            #[cfg(target_arch = "x86_64")]
            if self.avx2 {
                unsafe { update_avx2(from, &add[..c.adds], &sub[..c.subs], to) };
                continue;
            }
            update(from, &add[..c.adds], &sub[..c.subs], to);
        }
    }

    fn eval(&self, sums: &Sums, board: &Board) -> i32 {
        let side = board.side_to_move() as usize;
        let (own, other) = (&sums.0[side], &sums.0[1 - side]);
        #[cfg(target_arch = "x86_64")]
        let value = if self.avx2 {
            unsafe { value_avx2(self, own, other) }
        } else {
            value(self, own, other)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let value = value(self, own, other);
        (400.0 * (value as f64 + self.out_bias)).round_ties_even().clamp(-10000.0, 10000.0) as i32
    }
}
