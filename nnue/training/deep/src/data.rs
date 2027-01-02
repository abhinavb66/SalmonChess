//Training positions on disk: 32 bytes each, in files that can be read in place. A
//folder holds several (part_000.bin, ...), each in random order.

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::Mutex;

use cozy_chess::{Board, Color, Move, Piece};
use memmap2::Mmap;

use crate::uci;

pub const MEN: usize = 32;
const PARTS: usize = 64;
const PART_BUFFER: usize = 8192;        //positions held back per part before writing
pub const UNKNOWN: i8 = 2;
//The scale of values: a certain win. Stockfish's published `.q` files use it too.
pub const CERTAIN: f32 = 32_000.0;

//A position as the side to move sees it: its own men first, moving up the board.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Position {
    men: u64,               //occupied squares
    kinds: [u8; 16],        //4 bits per man, in order of square: piece, + 6 if the enemy's
    pub value: i16,         //expected result for the side to move, -CERTAIN to CERTAIN
    pub result: i8,         //1, 0 or -1 for the side to move, or UNKNOWN
    unused: [u8; 5],
}

impl Position {
    //`sets[whose][piece]`, the side to move's first, from White's view of the board.
    pub fn new(mut sets: [[u64; 6]; 2], white: bool, value: i16, result: i8) -> Position {
        let mut p = Position { value, result, ..Default::default() };
        if !white {
            for set in sets.iter_mut().flatten() {
                *set = set.swap_bytes();
            }
        }
        p.men = sets.iter().flatten().fold(0, |all, set| all | set);
        debug_assert!(p.men.count_ones() <= MEN as u32);
        for (kind, mut set) in sets.into_iter().flatten().enumerate() {
            while set != 0 {
                let below = (set & set.wrapping_neg()) - 1;
                let i = (p.men & below).count_ones() as usize;
                p.kinds[i / 2] |= (kind as u8) << (4 * (i % 2));
                set &= set - 1;
            }
        }
        p
    }

    pub fn from_board(board: &Board, value: i16, result: i8) -> Position {
        let own = board.side_to_move();
        let sets = [own, !own].map(|c| Piece::ALL.map(|p| board.colored_pieces(c, p).0));
        Position::new(sets, own == Color::White, value, result)
    }

    //The board again, with White to move and no castling rights, if it is a legal one.
    pub fn board(&self) -> Option<Board> {
        let mut men = [0; MEN];
        let n = self.men(&mut men);
        let mut builder = cozy_chess::BoardBuilder::empty();
        for &man in &men[..n] {
            let color = if man < 384 { Color::White } else { Color::Black };
            let square = cozy_chess::Square::index(man % 64);
            *builder.square_mut(square) = Some((Piece::index(man / 64 % 6), color));
        }
        builder.build().ok()
    }

    //Writes each man as (piece + 6 if the enemy's) * 64 + square, and returns how many.
    #[inline(always)]
    pub fn men(&self, to: &mut [usize; MEN]) -> usize {
        let (mut left, mut n) = (self.men, 0);
        while left != 0 {
            let kind = self.kinds[n / 2] >> (4 * (n % 2)) & 15;
            to[n] = kind as usize * 64 + left.trailing_zeros() as usize;
            left &= left - 1;
            n += 1;
        }
        n
    }
}

//Worth training on: the search resolves checks, captures and promotions itself and
//only asks the network about what is left.
pub fn is_quiet(board: &Board, best: Move) -> bool {
    board.checkers().is_empty() && best.promotion.is_none()
        && (!uci::is_capture(board, best) || uci::is_castling(board, best))
}

pub fn find_move(board: &Board, name: &str) -> Option<Move> {
    uci::legal_moves(board).into_iter().find(|&mv| uci::to_uci(board, mv) == name)
}

//The expected result by Stockfish's centipawns, as its own trainer reckons it.
pub fn value_of(centipawns: i32) -> i16 {
    let s = centipawns as f32 * 3.28;
    let win = |s: f32| 1.0 / (1.0 + ((270.0 - s) / 340.0).exp());
    ((win(s) - win(-s)) * CERTAIN) as i16
}

pub struct Rng(pub u64);

impl Rng {
    //splitmix64
    pub fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) % n
    }
}

fn bytes(positions: &[Position]) -> &[u8] {
    //Safety: Position is 32 bytes of plain integers without gaps.
    unsafe { std::slice::from_raw_parts(positions.as_ptr() as *const u8, 32 * positions.len()) }
}

//Scatters positions over the parts of a folder, and shuffles each at the end, so that
//neighbours in a file are not from the same game.
pub struct Writer {
    parts: Vec<Mutex<File>>,
}

//One thread's share of a Writer. Flushes when dropped.
pub struct Pen<'a> {
    writer: &'a Writer,
    held: Vec<Vec<Position>>,
    rng: Rng,
}

impl Writer {
    pub fn create(dir: &str) -> Writer {
        fs::create_dir_all(dir).unwrap();
        let part = |i| {
            let path = format!("{dir}/part_{i:03}.bin");
            let file = File::options().read(true).write(true).create_new(true).open(&path);
            Mutex::new(file.unwrap_or_else(|e| panic!("{path}: {e}")))
        };
        Writer { parts: (0..PARTS).map(part).collect() }
    }

    pub fn pen(&self, seed: u64) -> Pen<'_> {
        Pen { writer: self, held: vec![Vec::new(); PARTS], rng: Rng(seed) }
    }

    pub fn finish(self) {
        for (i, part) in self.parts.into_iter().enumerate() {
            let mut file = part.into_inner().unwrap();
            let mut raw = Vec::new();
            file.seek(SeekFrom::Start(0)).unwrap();
            file.read_to_end(&mut raw).unwrap();
            let mut order: Vec<[u8; 32]> =
                raw.chunks_exact(32).map(|p| p.try_into().unwrap()).collect();
            let mut rng = Rng(i as u64);
            for i in (1..order.len()).rev() {
                order.swap(i, rng.below(i as u64 + 1) as usize);
            }
            file.seek(SeekFrom::Start(0)).unwrap();
            file.write_all(order.as_flattened()).unwrap();
        }
    }
}

impl Pen<'_> {
    pub fn write(&mut self, position: Position) {
        let i = self.rng.below(PARTS as u64) as usize;
        self.held[i].push(position);
        if self.held[i].len() >= PART_BUFFER {
            self.flush(i);
        }
    }

    fn flush(&mut self, i: usize) {
        self.writer.parts[i].lock().unwrap().write_all(bytes(&self.held[i])).unwrap();
        self.held[i].clear();
    }
}

impl Drop for Pen<'_> {
    fn drop(&mut self) {
        (0..PARTS).for_each(|i| self.flush(i));
    }
}

//A folder of positions, mapped into memory.
pub struct Positions {
    parts: Vec<&'static [Position]>,
}

impl Positions {
    pub fn open(dir: &str) -> Positions {
        let list = fs::read_dir(dir).unwrap_or_else(|e| panic!("{dir}: {e}"));
        let mut paths: Vec<_> = list.map(|f| f.unwrap().path()).collect();
        paths.retain(|p| p.extension().is_some_and(|e| e == "bin") && p.metadata().unwrap().len() > 0);
        paths.sort();
        assert!(!paths.is_empty(), "{dir} has no positions");
        let open = |path| -> &'static [Position] {
            let file = File::open(path).unwrap();
            //Safety: nothing else writes to the files while they are trained on.
            let map = Box::leak(Box::new(unsafe { Mmap::map(&file) }.unwrap()));
            //Safety: maps are page-aligned, and every bit pattern is a valid Position.
            let (_, positions, rest) = unsafe { map.align_to::<Position>() };
            assert!(rest.is_empty(), "{dir} is incomplete");
            positions
        };
        Positions { parts: paths.iter().map(open).collect() }
    }

    pub fn len(&self) -> usize {
        self.parts.iter().map(|p| p.len()).sum()
    }

    //`n` positions from number `from` on, or fewer at the end of a part.
    pub fn slice(&self, mut from: usize, n: usize) -> &'static [Position] {
        for part in &self.parts {
            if from < part.len() {
                return &part[from..part.len().min(from + n)];
            }
            from -= part.len();
        }
        &[]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    //Every man is where the board has it, seen from the side to move.
    #[test]
    fn a_position_holds_the_board() {
        for fen in ["r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1"] {
            let board: Board = fen.parse().unwrap();
            let own = board.side_to_move();
            let mut men = [0; MEN];
            let n = Position::from_board(&board, 0, 0).men(&mut men);
            assert_eq!(n, board.occupied().len() as usize);
            for &man in &men[..n] {
                let square = man % 64 ^ if own == Color::White { 0 } else { 56 };
                let square = cozy_chess::Square::index(square);
                assert_eq!(board.piece_on(square).unwrap() as usize, man / 64 % 6);
                assert_eq!(board.color_on(square).unwrap() != own, man >= 384);
            }
        }
    }

    #[test]
    fn values_grow_with_centipawns() {
        assert_eq!(value_of(0), 0);
        assert_eq!(value_of(-150), -value_of(150));
        assert!(value_of(100) > 10_000 && value_of(3000) > 31_900);
    }
}
