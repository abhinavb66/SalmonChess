//Training positions on disk, in two files that can be read in place:
//  inputs.bin  32 u16 per position: valuenet's inputs for the side to move, before
//              any mirroring (piece, square and whose), padded with NONE
//  scores.bin  one i16 per position: Stockfish's centipawns for the side to move

use std::fs::{self, File};
use std::io::{BufWriter, Write};

use cozy_chess::{Board, Color, Move, Piece};
use memmap2::Mmap;

use crate::uci;

pub const MEN: usize = 32;
pub const NONE: u16 = 768;
pub const SCORE_LIMIT: i32 = 3000;      //also stands for mate

//Worth training on: the search resolves checks, captures and promotions itself and
//only asks the network about what is left.
pub fn is_quiet(board: &Board, best: Move) -> bool {
    board.checkers().is_empty() && best.promotion.is_none()
        && (!uci::is_capture(board, best) || uci::is_castling(board, best))
}

pub fn find_move(board: &Board, name: &str) -> Option<Move> {
    uci::legal_moves(board).into_iter().find(|&mv| uci::to_uci(board, mv) == name)
}

fn inputs(board: &Board) -> [u16; MEN] {
    let own = board.side_to_move();
    let flip = if own == Color::White { 0 } else { 56 };
    let mut inputs = [NONE; MEN];
    let mut free = inputs.iter_mut();
    for color in Color::ALL {
        for piece in Piece::ALL {
            for square in board.colored_pieces(color, piece) {
                let index = (color != own) as usize * 384 + piece as usize * 64
                    + (square as usize ^ flip);
                *free.next().expect("at most 32 pieces") = index as u16;
            }
        }
    }
    inputs
}

pub struct Writer {
    inputs: BufWriter<File>,
    scores: BufWriter<File>,
}

impl Writer {
    pub fn create(dir: &str) -> Writer {
        fs::create_dir_all(dir).unwrap();
        let file = |name| BufWriter::new(File::create_new(format!("{dir}/{name}.bin")).unwrap());
        Writer { inputs: file("inputs"), scores: file("scores") }
    }

    pub fn write(&mut self, board: &Board, score: i32) {
        for index in inputs(board) {
            self.inputs.write_all(&index.to_le_bytes()).unwrap();
        }
        let score = score.clamp(-SCORE_LIMIT, SCORE_LIMIT) as i16;
        self.scores.write_all(&score.to_le_bytes()).unwrap();
    }
}

//A directory of positions, mapped into memory.
#[derive(Clone, Copy)]
pub struct Positions {
    pub inputs: &'static [[u16; MEN]],
    pub scores: &'static [i16],
}

impl Positions {
    pub fn open(dir: &str) -> Positions {
        let map = |name: &str| -> &'static [u8] {
            let path = format!("{dir}/{name}.bin");
            let file = File::open(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
            //Safety: nothing else writes to the files while they are trained on.
            Box::leak(Box::new(unsafe { Mmap::map(&file) }.unwrap()))
        };
        let (inputs, scores) = (map("inputs"), map("scores"));
        assert_eq!(inputs.len(), scores.len() * MEN, "{dir} is incomplete");
        //Safety: maps are page-aligned, and every bit pattern is a valid integer.
        let (_, inputs, _) = unsafe { inputs.align_to::<[u16; MEN]>() };
        let (_, scores, _) = unsafe { scores.align_to::<i16>() };
        Positions { inputs, scores }
    }

    pub fn len(&self) -> usize {
        self.scores.len()
    }

    pub fn range(&self, from: usize, to: usize) -> Positions {
        Positions { inputs: &self.inputs[from..to], scores: &self.scores[from..to] }
    }
}
