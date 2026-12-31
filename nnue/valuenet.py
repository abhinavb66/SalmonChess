#DeepSalmon's own network: a value head only, in whole numbers throughout, so that
#rust/src/valuenet.rs gives exactly the same scores.
#
#  768 inputs per side, as in network.py but seen with the side's own king on
#  files e-h (mirrored if it isn't)
#    -> HIDDEN sums per side (weights x 255), clamped to 0..255 and squared
#    -> one of 8 outputs, by the number of pieces left (weights x 512)

import cozy_chess as cc
import numpy as np

INPUTS = 768
HIDDEN = 512
OUTPUTS = 8

ONE = 255                       #an activation of 1
UNIT = 255 * 255 * 256          #an output of 1, which is 400 centipawns
EVAL_LIMIT = 10000

_COLORS = (cc.Color.White, cc.Color.Black)


#What to xor a square with to see it from `view`'s side
def _flip(board, view):
    flip = 0 if view == cc.Color.White else 56
    return flip if (int(board.king(view)) ^ flip) % 8 >= 4 else flip ^ 7


#A move's pieces as (color, piece, square): those that arrive and those that leave
def _changes(board, move):
    side = board.side_to_move()
    start, end = int(move.from_square), int(move.to_square)
    piece, target = board.piece_on(move.from_square), board.piece_on(move.to_square)
    if target is not None and board.color_on(move.to_square) == side:       #castling
        rank, short = start - start % 8, end > start
        return ([(side, cc.Piece.King, rank + (6 if short else 2)),
                 (side, cc.Piece.Rook, rank + (5 if short else 3))],
                [(side, cc.Piece.King, start), (side, cc.Piece.Rook, end)])
    gone = [(side, piece, start)]
    if target is not None:
        gone.append((~side, target, end))
    elif piece == cc.Piece.Pawn and start % 8 != end % 8:                   #en passant
        gone.append((~side, cc.Piece.Pawn, start - start % 8 + end % 8))
    return [(side, move.promotion or piece, end)], gone


class ValueNet:
    def __init__(self, inputs, bias, outputs, output_bias):
        self.inputs = np.ascontiguousarray(inputs, dtype=np.int16)              #[768, HIDDEN]
        self.bias = np.ascontiguousarray(bias, dtype=np.int16)                  #[HIDDEN]
        self.outputs = np.ascontiguousarray(outputs, dtype=np.int16)            #[8, 2 * HIDDEN]
        self.output_bias = np.ascontiguousarray(output_bias, dtype=np.int64)    #[8], x UNIT

    def _row(self, view, flip, piece):
        color, kind, square = piece
        return self.inputs[(color != view) * 384 + int(kind) * 64 + (square ^ flip)]

    def _fresh(self, board, view):
        flip = _flip(board, view)
        return self.bias + sum(
            self._row(view, flip, (color, piece, int(square)))
            for color in _COLORS for piece in cc.Piece.ALL
            for square in board.colored_pieces(color, piece))

    #The sums from White's and Black's view
    def root(self, board):
        return tuple(self._fresh(board, view) for view in _COLORS)

    def child(self, sums, board, move, after):
        came, gone = _changes(board, move)
        new = []
        for view, row in zip(_COLORS, sums):
            flip = _flip(after, view)
            if flip != _flip(board, view):
                new.append(self._fresh(after, view))
                continue
            for piece in came:
                row = row + self._row(view, flip, piece)
            for piece in gone:
                row = row - self._row(view, flip, piece)
            new.append(row)
        return tuple(new)

    #Centipawns from the side to move's view
    def eval(self, sums, board):
        if board.side_to_move() == cc.Color.Black:
            sums = sums[::-1]
        output = (len(board.occupied()) - 2) // 4
        x = np.concatenate(sums).clip(0, ONE).astype(np.int64)
        total = int((x * x >> 1) @ self.outputs[output]) + int(self.output_bias[output])
        cp = abs(total) * 400 // UNIT
        return min(cp, EVAL_LIMIT) * (1 if total >= 0 else -1)

    def save(self, path):
        np.savez_compressed(path, inputs=self.inputs, bias=self.bias, outputs=self.outputs,
                            output_bias=self.output_bias)

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            return cls(z["inputs"], z["bias"], z["outputs"], z["output_bias"])


#Random net with a fixed seed, for tests and as a fallback without a trained one. It
#knows about what the pieces are worth, or searches would look nothing like real ones.
def make_random_net(seed=0):
    rng = np.random.default_rng(seed)
    net = ValueNet(rng.integers(-40, 41, (INPUTS, HIDDEN)), rng.integers(-40, 41, HIDDEN),
                   rng.integers(-60, 61, (OUTPUTS, 2 * HIDDEN)),
                   rng.integers(-UNIT // 8, UNIT // 8, OUTPUTS))
    #One side's square minus the other's, (128 + m)^2 - (128 - m)^2, is linear in m.
    worth = np.repeat([3, 9, 10, 15, 27, 0], 64)[:, None]
    net.inputs[:384, :64], net.inputs[384:, :64], net.bias[:64] = worth, -worth, 128
    net.outputs[:, :64], net.outputs[:, HIDDEN:HIDDEN + 64] = 85, -85
    return net
