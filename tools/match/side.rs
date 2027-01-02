//One side of a match: a checkout's DeepSalmon with its network. run.sh compiles this
//file twice, next to each checkout's rust/src files.
#![allow(dead_code)]
mod ab;
mod classic;
mod deep;
mod mcts;
mod net;
mod uci;
mod valuenet;
mod weights;

use cozy_chess::{Board, Move};

pub struct Net(valuenet::ValueNet);

pub struct Side<'a> {
    net: &'a Net,
    engine: deep::Engine,
}

impl Net {
    pub fn read(path: &str) -> Net {
        Net(weights::read(path))
    }
}

impl<'a> Side<'a> {
    pub fn new(net: &'a Net) -> Self {
        Side { net, engine: deep::Engine::new(16, true) }
    }

    //The move, its score for the side to move (mates beyond +-900,000), and nodes and
    //depth searched. `history` is the hashes of the positions before this one.
    pub fn play(&mut self, board: &Board, history: &[u64], seconds: f64) -> (Move, i32, u64, u32) {
        let r = self.engine.best_move(&self.net.0, board, history, 199, seconds, None);
        let moves = uci::legal_moves(board);
        let mv = moves.into_iter().find(|&m| uci::to_uci(board, m) == r.best_uci).unwrap();
        (mv, r.score, r.nodes, r.depth as u32)
    }
}

//Whether the game is over, not counting repetitions: None, or whether it is mate.
pub fn finished(board: &Board) -> Option<bool> {
    if uci::legal_moves(board).is_empty() {
        return Some(!board.checkers().is_empty());
    }
    uci::terminal_result(board).is_some().then_some(false)
}
