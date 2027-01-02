# SalmonChess

A hobby chess project: a few chess engines written in Python and Rust, and a
local web page where you can play against them.

![Playing White against Salmon in the web UI](docs/images/play.png)

## Play

You need Python 3.11, 3.12 or 3.13 (not 3.14 yet: installing the
`cozy-chess-py` dependency fails there). Clone this repository, then from its
folder:

```
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python UI/server.py
```

Open <http://127.0.0.1:5000>, pick an engine and your colour, and play. You can
also watch two engines play each other. The page loads its board and icons from
public CDNs, so it needs an internet connection.

## Make the engines much stronger (optional)

The search code also exists in Rust. Install a
[Rust toolchain](https://rustup.rs), then, in the same virtual environment:

```
pip install ./rust
```

Restart the web UI and the engines use it automatically. Without it they fall
back to Python and play considerably weaker. Run the command again after pulling
changes to `rust/`.

## The engines

| Engine | How it picks a move | Rating with Rust |
|---|---|---|
| [`DeepSalmon.py`](DeepSalmon.py) | Alpha-beta search that looks deeper by spending little time on unpromising moves, scoring positions with a neural network of its own | about 3490 |
| [`Salmon.py`](Salmon.py) | Classical alpha-beta search with a hand-written evaluation | about 2590 |
| [`SalmonNNUEPure.py`](SalmonNNUEPure.py) | Alpha-beta search, scoring positions with a neural network | about 2580 |
| [`SalmonNNUE.py`](SalmonNNUE.py) | Monte Carlo tree search guided by the same network | about 2530 |
| [`SalmonPolicy.py`](SalmonPolicy.py) | The network's first-choice move, with no search at all | about 880 (rough) |

**DeepSalmon is clearly the strongest.** An earlier version, rated about 3270, won 114 and
drew 6 of 120 games against Salmon, SalmonNNUEPure and SalmonNNUE, 40 against each. The
current one (0.3) played 600 games at 1 second a move on one core against Stockfish at
UCI_Elo 3190, its highest rated setting, with 0.3 seconds a move. It won 424, drew 169 and
lost 7, which is 85%, or a rating between 3452 and 3530. It also won 83, drew 16 and lost 1
of 100 games against Ethereal 12, an independent engine, with 1 second a move for both.
Stockfish's ratings were measured at longer times, so read DeepSalmon's as "about 300
above this opponent", not as a place on a rating list.

The next three ratings are each roughly ±30, so **Salmon and SalmonNNUEPure are
too close to rank**, and SalmonNNUE is probably slightly weaker. They come from
720 to 960 games each, played in CI at 1 second a move against Stockfish limited
to UCI_Elo 2300, 2500 and 2700 (Stockfish had 0.3 seconds a move). They are not
human or online ratings, and they shift with the opponents used. SalmonPolicy's
is only a rough estimate, from 200 games against Stockfish's weakest setting
(1320). The web UI shows the same ratings, whether or not the Rust version is
built.

Without Rust, Salmon measured about 2360 against the same opponents. There are
no comparable figures for the other engines in Python.

All of them speak [UCI](https://en.wikipedia.org/wiki/Universal_Chess_Interface),
so they also work in chess programs that accept UCI engines: run the engine
script with the Python from your virtual environment.

Salmon can also use an opening book and Syzygy endgame tables. Both are off by
default. Set them before starting the engine or the web UI:

```
export SALMON_BOOK=books/salmon_book.bin    # included in the repository
export SALMON_SYZYGY=/path/to/syzygy        # tables you download yourself
```

## Run the tests

In bash or zsh, with the virtual environment active:

```
for t in test_*.py; do python "$t" || echo "FAILED: $t"; done
```

This takes a minute or two. Any failure is listed with `FAILED:`. Some checks skip
themselves when an optional piece is missing, such as the Rust extension or
PyTorch.

## How it works

- [`minimax.py`](minimax.py) and [`eval.py`](eval.py): the classical search and
  evaluation
- [`nnue/`](nnue): the networks, the four searches that use them, and training
- [`rust/`](rust): the Rust versions of the searches
- [`nets/README.md`](nets/README.md): the trained networks and their history
- [`ci/`](ci): how pull requests are checked for strength and speed
- [`CLAUDE.md`](CLAUDE.md): detailed developer notes
