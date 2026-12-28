//Salmon's evaluation, eval.py's incremental half: material plus piece-square
//tables, with separate pawn and king tables for the endgame, and positional
//terms read off the board at the leaf. The tables and weights are eval.py's, as
//White reads them. New evaluation terms go here and in eval.py: a term's count
//function and weights join `positional`.

use cozy_chess::{
    get_bishop_moves, get_rook_moves, BitBoard, Board, Color, Move, Piece, Square,
};

use crate::ab::{piece_value, Evaluator};

//Non-pawn material at or below which the endgame tables apply.
const ENDGAME: i32 = 1300;

#[rustfmt::skip]
const PAWN: [i32; 64] = [
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 10, 10, -20, -20, 10, 10, 0,
    0, -5, -10, 5, 5, -15, -5, 0,
    -5, 0, 0, 20, 20, 0, 0, -5,
    0, 5, 10, 25, 25, 10, 5, 0,
    10, 10, 20, 30, 30, 20, 10, 10,
    75, 100, 75, 65, 65, 75, 100, 75,
    0, 0, 0, 0, 0, 0, 0, 0,
];

#[rustfmt::skip]
const PAWN_END: [i32; 64] = [
    0, 0, 0, 0, 0, 0, 0, 0,
    10, 10, 10, 10, 10, 10, 10, 10,
    15, 15, 15, 15, 15, 15, 15, 15,
    20, 20, 20, 25, 25, 20, 20, 20,
    25, 25, 25, 30, 30, 25, 25, 25,
    30, 30, 35, 40, 40, 35, 30, 30,
    80, 80, 80, 80, 80, 80, 80, 80,
    0, 0, 0, 0, 0, 0, 0, 0,
];

#[rustfmt::skip]
const KNIGHT: [i32; 64] = [
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20, 0, 0, 0, 0, -20, -40,
    -30, 0, 10, 15, 15, 10, 0, -30,
    -30, 5, 15, 20, 20, 15, 5, -30,
    -30, 0, 15, 20, 20, 15, 0, -30,
    -30, 5, 25, 35, 35, 25, 5, -30,
    -40, -20, 0, 5, 5, 0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
];

#[rustfmt::skip]
const BISHOP: [i32; 64] = [
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10, 5, 0, 0, 0, 0, 5, -10,
    -10, 10, 10, 10, 10, 10, 10, -10,
    -10, 0, 10, 10, 10, 10, 0, -10,
    -10, 5, 5, 10, 10, 5, 5, -10,
    -10, 0, 5, 10, 10, 5, 0, -10,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
];

#[rustfmt::skip]
const ROOK: [i32; 64] = [
    0, 0, 0, 5, 5, 0, 0, 0,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    5, 10, 10, 10, 10, 10, 10, 5,
    0, 0, 0, 0, 0, 0, 0, 0,
];

#[rustfmt::skip]
const QUEEN: [i32; 64] = [
    -20, -10, -10, -5, -5, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 5, 5, 5, 0, -10,
    -5, 0, 5, 5, 5, 5, 0, -5,
    0, 0, 5, 5, 5, 5, 0, -5,
    -10, 5, 5, 5, 5, 5, 0, -10,
    -10, 0, 5, 0, 0, 0, 0, -10,
    -20, -10, -10, -5, -5, -10, -10, -20,
];

#[rustfmt::skip]
const KING: [i32; 64] = [
    20, 30, 10, 0, 0, 10, 30, 20,
    20, 20, 0, 0, 0, 0, 20, 20,
    -10, -20, -20, -20, -20, -20, -20, -10,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
];

#[rustfmt::skip]
const KING_END: [i32; 64] = [
    -50, -40, -30, -20, -20, -30, -40, -50,
    -30, -20, -10, 0, 0, -10, -20, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -30, 0, 0, 0, 0, -30, -30,
    -50, -30, -30, -30, -30, -30, -30, -50,
];

const FILE_A: u64 = 0x0101_0101_0101_0101;

fn file_mask(f: usize) -> u64 {
    FILE_A << f
}

fn adjacent_files(f: usize) -> u64 {
    (if f > 0 { file_mask(f - 1) } else { 0 }) | (if f < 7 { file_mask(f + 1) } else { 0 })
}

//eval._AHEAD: the squares further up the board on that file and beside it.
fn ahead(color: Color, sq: usize) -> u64 {
    let rank = sq / 8;
    let ranks = match color {
        Color::White => u64::MAX.checked_shl(8 * (rank as u32 + 1)).unwrap_or(0),
        Color::Black => (1u64 << (8 * rank)) - 1,
    };
    ranks & (file_mask(sq % 8) | adjacent_files(sq % 8))
}

fn pieces(board: &Board, color: Color, piece: Piece) -> BitBoard {
    board.colored_pieces(color, piece)
}

//eval.passed_pawns
fn passed_pawns(board: &Board) -> [i32; 6] {
    let mut counts = [0; 6];
    for (color, sign) in [(Color::White, 1), (Color::Black, -1)] {
        let own = pieces(board, color, Piece::Pawn).0;
        let enemy = pieces(board, !color, Piece::Pawn).0;
        for sq in pieces(board, color, Piece::Pawn) {
            let sq = sq as usize;
            let path = ahead(color, sq);
            if path & enemy == 0 && path & file_mask(sq % 8) & own == 0 {
                let rank = if color == Color::White { sq / 8 } else { 7 - sq / 8 };
                counts[rank - 1] += sign;
            }
        }
    }
    counts
}

//Every square a colour's pawns attack.
fn pawn_attacks(pawns: u64, color: Color) -> u64 {
    let (west, east) = (pawns & !file_mask(0), pawns & !file_mask(7));
    match color {
        Color::White => west << 7 | east << 9,
        Color::Black => west >> 9 | east >> 7,
    }
}

fn attacks(piece: Piece, sq: Square, blockers: BitBoard) -> u64 {
    match piece {
        Piece::Bishop => get_bishop_moves(sq, blockers).0,
        Piece::Rook => get_rook_moves(sq, blockers).0,
        _ => get_bishop_moves(sq, blockers).0 | get_rook_moves(sq, blockers).0,
    }
}

//eval.mobility
fn mobility(board: &Board) -> [i32; 3] {
    let blockers = board.occupied();
    let mut counts = [0; 3];
    for (color, sign) in [(Color::White, 1), (Color::Black, -1)] {
        let enemy_pawns = pieces(board, !color, Piece::Pawn).0;
        let free = !(board.colors(color).0 | pawn_attacks(enemy_pawns, !color));
        let kinds = [(Piece::Bishop, 6), (Piece::Rook, 7), (Piece::Queen, 13)];
        for (i, (piece, typical)) in kinds.into_iter().enumerate() {
            for sq in pieces(board, color, piece) {
                let n = (attacks(piece, sq, blockers) & free).count_ones() as i32;
                counts[i] += sign * (n - typical);
            }
        }
    }
    counts
}

const PASSED_MID: [i32; 6] = [-11, -18, -13, 2, 39, 40];
const PASSED_END: [i32; 6] = [22, 13, 22, 40, 74, 74];

const MOBILITY_MID: [i32; 3] = [4, 6, 2];
const MOBILITY_END: [i32; 3] = [5, 1, 0];

//eval.phaseVals: what a piece's value gains in each phase.
fn phase_value(piece: Piece) -> (i32, i32) {
    match piece {
        Piece::Knight => (-20, -51),
        Piece::Bishop => (12, -25),
        Piece::Rook => (23, 22),
        Piece::Queen => (65, -11),
        Piece::Pawn | Piece::King => (0, 0),
    }
}

fn weigh<const N: usize>(score: &mut (i32, i32), counts: [i32; N], mid: &[i32; N], end: &[i32; N]) {
    for i in 0..N {
        score.0 += mid[i] * counts[i];
        score.1 += end[i] * counts[i];
    }
}

//eval.terms: the positional terms' (middlegame, endgame) scores.
fn positional(board: &Board) -> (i32, i32) {
    let mut score = (0, 0);
    weigh(&mut score, passed_pawns(board), &PASSED_MID, &PASSED_END);
    weigh(&mut score, mobility(board), &MOBILITY_MID, &MOBILITY_END);
    score
}

//(middlegame, endgame) value of a piece on a square, White-positive. Black
//reads the tables reversed (rank and file both), except the queen's.
fn square_value(color: Color, piece: Piece, sq: usize) -> (i32, i32) {
    let (mid, end) = match piece {
        Piece::Pawn => (&PAWN, &PAWN_END),
        Piece::Knight => (&KNIGHT, &KNIGHT),
        Piece::Bishop => (&BISHOP, &BISHOP),
        Piece::Rook => (&ROOK, &ROOK),
        Piece::Queen => (&QUEEN, &QUEEN),
        Piece::King => (&KING, &KING_END),
    };
    let (sign, i) = match color {
        Color::White => (1, sq),
        Color::Black if piece == Piece::Queen => (-1, sq),
        Color::Black => (-1, 63 - sq),
    };
    let (value, extra) = (piece_value(piece), phase_value(piece));
    (sign * (value + extra.0 + mid[i]), sign * (value + extra.1 + end[i]))
}

//A piece's weight in the middlegame/endgame switch.
fn phase(piece: Piece) -> i32 {
    match piece {
        Piece::Pawn | Piece::King => 0,
        p => piece_value(p),
    }
}

//Both sums and the non-pawn material, so the table switch is only a choice.
#[derive(Clone, Copy, Default)]
pub struct State {
    mg: i32,
    eg: i32,
    material: i32,
}

impl State {
    fn add(&mut self, color: Color, piece: Piece, sq: usize) {
        let (mg, eg) = square_value(color, piece, sq);
        self.mg += mg;
        self.eg += eg;
        self.material += phase(piece);
    }

    fn remove(&mut self, color: Color, piece: Piece, sq: usize) {
        let (mg, eg) = square_value(color, piece, sq);
        self.mg -= mg;
        self.eg -= eg;
        self.material -= phase(piece);
    }

    //White-relative centipawns without the positional terms (eval.score).
    fn score(&self) -> i32 {
        if self.material <= ENDGAME { self.eg } else { self.mg }
    }
}

pub struct Classic;

impl Evaluator for Classic {
    type State = State;

    fn root(&self, board: &Board) -> State {
        let mut state = State::default();
        for &color in &[Color::White, Color::Black] {
            for &piece in &Piece::ALL {
                for sq in board.colored_pieces(color, piece) {
                    state.add(color, piece, sq as usize);
                }
            }
        }
        state
    }

    //eval.update: the state after `mv`, from the pre-move board.
    fn child(&self, state: &State, before: &Board, mv: Move, _after: &Board) -> State {
        let mut state = *state;
        let (from, to) = (mv.from as usize, mv.to as usize);
        let stm = before.side_to_move();
        let piece = before.piece_on(mv.from).unwrap();
        let victim = before.piece_on(mv.to);

        //cozy castles by moving the king onto its own rook
        if victim.is_some() && before.color_on(mv.to) == Some(stm) {
            let (rank, short) = (from - from % 8, to > from);
            state.remove(stm, Piece::King, from);
            state.remove(stm, Piece::Rook, to);
            state.add(stm, Piece::King, rank + if short { 6 } else { 2 });
            state.add(stm, Piece::Rook, rank + if short { 5 } else { 3 });
            return state;
        }

        state.remove(stm, piece, from);
        state.add(stm, mv.promotion.unwrap_or(piece), to);
        if let Some(v) = victim {
            state.remove(!stm, v, to);
        } else if piece == Piece::Pawn && from % 8 != to % 8 {
            //en passant
            let square = if stm == Color::White { to - 8 } else { to + 8 };
            state.remove(!stm, Piece::Pawn, square);
        }
        state
    }

    fn rough(&self, state: &State, stm: Color) -> Option<i32> {
        Some(if stm == Color::White { state.score() } else { -state.score() })
    }

    fn eval(&self, state: &State, board: &Board) -> i32 {
        match board.side_to_move() {
            Color::White => self.white_score(state, board),
            Color::Black => -self.white_score(state, board),
        }
    }
}

impl Classic {
    //White-relative centipawns (eval.evaluate).
    pub fn white_score(&self, state: &State, board: &Board) -> i32 {
        let terms = positional(board);
        state.score() + if state.material <= ENDGAME { terms.1 } else { terms.0 }
    }
}
