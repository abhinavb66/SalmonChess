#DeepSalmon's own network: a value head only, in whole numbers throughout, so that
#rust/src/valuenet.rs gives exactly the same scores.
#
#  768 inputs per side for each zone its king can be in, as in network.py but seen with
#  the side's own king on files e-h (mirrored if it isn't)
#    -> SUMS per side (weights x 255), clamped to 0..255; the first half times the
#       second gives SUMS / 2 values of 0..127 per side
#    -> FIRST (weights x 64), clamped, and their squares
#    -> SECOND (weights x 512), clamped
#    -> 1 (weights x 512), the logit of the expected result
#  The layers after the sums have 8 sets of weights, chosen by the number of men left.

import cozy_chess as cc
import numpy as np

ZONES = 8
#Zones of the king by rank from its own side, and file from e to h
_ZONE_OF = [[0, 1, 2, 3], [4, 4, 5, 5], [6] * 4, [6] * 4] + [[7] * 4] * 4
INPUTS = 768 * ZONES
SUMS = 1024
FIRST = 16
SECOND = 32
OUTPUTS = 8

ONE = 255                       #an activation of 1 in the sums
UNIT = 8128                     #and in the later layers: 255 * 255 / 512 * 64
CENTIPAWNS = 1212               #to an output of 1, x 10
EVAL_LIMIT = 10000

#The weights: name, type and shape, in the order of the trainer's file
LAYOUT = (("inputs", "<i2", (INPUTS, SUMS)), ("bias", "<i2", (SUMS,)),
          ("first", "<i1", (OUTPUTS, FIRST, SUMS)), ("first_bias", "<i4", (OUTPUTS, FIRST)),
          ("second", "<i2", (OUTPUTS, SECOND, 2 * FIRST)), ("second_bias", "<i4", (OUTPUTS, SECOND)),
          ("last", "<i2", (OUTPUTS, SECOND)), ("last_bias", "<i4", (OUTPUTS,)))

_COLORS = (cc.Color.White, cc.Color.Black)


#What to xor a square with to see it from `view`'s side
def _flip(board, view):
    flip = 0 if view == cc.Color.White else 56
    return flip if (int(board.king(view)) ^ flip) % 8 >= 4 else flip ^ 7


#How `view` sees the board: the flip and its king's zone
def _seen(board, view):
    flip = _flip(board, view)
    king = int(board.king(view)) ^ flip
    return flip, _ZONE_OF[king // 8][king % 8 - 4]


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
    #The arrays of LAYOUT by name
    def __init__(self, **weights):
        for name, kind, shape in LAYOUT:
            array = np.ascontiguousarray(weights[name], dtype=kind)
            if array.shape != shape:
                raise ValueError(f"{name} is {array.shape} instead of {shape}")
            setattr(self, name, array)

    def _row(self, view, seen, piece):
        color, kind, square = piece
        flip, zone = seen
        return self.inputs[zone * 768 + (color != view) * 384 + int(kind) * 64 + (square ^ flip)]

    def _fresh(self, board, view):
        seen = _seen(board, view)
        return self.bias + sum(
            self._row(view, seen, (color, piece, int(square)))
            for color in _COLORS for piece in cc.Piece.ALL
            for square in board.colored_pieces(color, piece))

    #The sums from White's and Black's view
    def root(self, board):
        return tuple(self._fresh(board, view) for view in _COLORS)

    def child(self, sums, board, move, after):
        came, gone = _changes(board, move)
        new = []
        for view, row in zip(_COLORS, sums):
            seen = _seen(after, view)
            if seen != _seen(board, view):
                new.append(self._fresh(after, view))
                continue
            for piece in came:
                row = row + self._row(view, seen, piece)
            for piece in gone:
                row = row - self._row(view, seen, piece)
            new.append(row)
        return tuple(new)

    #Centipawns from the side to move's view
    def eval(self, sums, board):
        if board.side_to_move() == cc.Color.Black:
            sums = sums[::-1]
        k = (len(board.occupied()) - 2) // 4
        halves = np.stack(sums).clip(0, ONE).astype(np.int64).reshape(2, 2, SUMS // 2)
        pairs = (halves[:, 0] * halves[:, 1] >> 9).ravel()
        x = (self.first[k] @ pairs + self.first_bias[k]).clip(-UNIT, UNIT)
        x = np.concatenate((x.clip(0), x * x >> 13))
        x = (self.second[k] @ x + self.second_bias[k] >> 9).clip(0, UNIT)
        total = int(self.last[k] @ x) + int(self.last_bias[k])
        cp = abs(total) * CENTIPAWNS // (10 * 512 * UNIT)
        return min(cp, EVAL_LIMIT) * (1 if total >= 0 else -1)

    #The weights as the trainer writes them, which is what the Rust version reads
    def to_bytes(self):
        return b"".join(getattr(self, name).tobytes() for name, _, _ in LAYOUT)

    @classmethod
    def from_bytes(cls, data):
        sizes = [np.dtype(kind).itemsize * int(np.prod(shape)) for _, kind, shape in LAYOUT]
        if len(data) != sum(sizes):
            raise ValueError(f"{len(data)} bytes of weights instead of {sum(sizes)}")
        weights, start = {}, 0
        for (name, kind, shape), size in zip(LAYOUT, sizes):
            weights[name] = np.frombuffer(data[start:start + size], dtype=kind).reshape(shape)
            start += size
        return cls(**weights)

    def save(self, path):
        np.savez_compressed(path, **{name: getattr(self, name) for name, _, _ in LAYOUT})

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            weights = {name: z[name] for name in z.files}
        missing = [name for name, _, _ in LAYOUT if name not in weights]
        try:
            if missing:
                raise ValueError(f"it has no {', '.join(missing)}")
            return cls(**weights)
        except ValueError as error:
            raise ValueError(f"{path} is not a network for this version: {error}") from None


#Random net with a fixed seed, for tests and as a fallback without a trained one. It
#knows about what the pieces are worth, or searches would look nothing like real ones.
#`noise` is the size of everything else it believes.
def make_random_net(seed=0, noise=1):
    rng = np.random.default_rng(seed)
    random = lambda limit, *shape: rng.integers(-limit, limit + 1, shape)
    net = ValueNet(**{name: np.zeros(shape, dtype=kind) for name, kind, shape in LAYOUT})
    net.inputs[:], net.bias[:] = random(40, INPUTS, SUMS), 60 + random(60, SUMS)
    #The first 64 sums hold one's own material minus the other's, times 3, plus 128.
    #What they are multiplied with is always 1.
    half, count = SUMS // 2, 64
    worth = np.repeat([3, 9, 10, 15, 27, 0], 64)
    net.inputs[:, :count] = np.tile(np.concatenate((worth, -worth)), ZONES)[:, None]
    net.inputs[:, half:half + count] = 0
    net.bias[:count], net.bias[half:half + count] = 128, ONE
    #Two of the first layer compare the sides' sums, one for each sign, and 14 each of
    #the second pass that on at 100 centipawns a pawn. The rest is noise.
    net.first[:, 2:], net.first_bias[:, 2:] = random(8, OUTPUTS, FIRST - 2, SUMS), random(2000, OUTPUTS, FIRST - 2)
    net.second[:, 28:], net.second_bias[:, 28:] = random(300, OUTPUTS, 4, 2 * FIRST), random(1 << 20, OUTPUTS, 4)
    net.last[:, 28:] = noise * random(200, OUTPUTS, 4)
    for i, sign in enumerate((1, -1)):
        net.first[:, i, :count], net.first[:, i, half:half + count] = 2 * sign, -2 * sign
        net.second[:, 14 * i:14 * i + 14, i], net.last[:, 14 * i:14 * i + 14] = 512, 640 * sign
    return net
