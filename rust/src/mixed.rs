//DeepSalmon's evaluation: the average of the network's (net.rs or fastnet.rs) and
//Salmon's hand-written one. They err in different ways, and together they beat
//either alone. nnue/deep.py's MixedEval is the reference.

use cozy_chess::{Board, Move};

use crate::ab::Evaluator;
use crate::classic::Classic;

pub struct Mixed<'a, N>(pub &'a N);

impl<N: Evaluator> Evaluator for Mixed<'_, N> {
    type State = (N::State, <Classic as Evaluator>::State);

    fn root(&self, board: &Board) -> Self::State {
        (self.0.root(board), Classic.root(board))
    }

    fn child(&self, state: &Self::State, before: &Board, mv: Move, after: &Board) -> Self::State {
        (self.0.child(&state.0, before, mv, after), Classic.child(&state.1, before, mv, after))
    }

    fn advance(
        &self, state: &Self::State, before: &Board, mv: Move, after: &Board, next: &mut Self::State,
    ) {
        self.0.advance(&state.0, before, mv, after, &mut next.0);
        Classic.advance(&state.1, before, mv, after, &mut next.1);
    }

    fn eval(&self, state: &Self::State, board: &Board) -> i32 {
        (self.0.eval(&state.0, board) + Classic.eval(&state.1, board)) / 2
    }
}
