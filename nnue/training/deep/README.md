# Training DeepSalmon's network

DeepSalmon plays a small network of its own (`nnue/valuenet.py`), trained by this Rust
program on a CPU. It can learn from three kinds of positions, each with the result the
side to move can expect:

- **Published positions**: billions from the games Stockfish and Leela train on, scored
  by a strong Leela network (Open Database License). Only the files with `.q` in their
  names, whose scores are expected results.
- **DeepSalmon's own searches**, scored by Stockfish 17.1. A search spends much of its
  time in lopsided positions that games hardly ever contain. A network trained on 500M
  of the published positions alone lost to one trained on 43M from searches by 52 Elo.
- **People's games**, from Lichess's public evaluations (CC0).

None are in check, and in none is the best move a capture or promotion. That matters:
DeepSalmon searches those moves before it trusts an evaluation, and a network trained to
guess at them lost by 92 Elo.
A folder of positions takes 32 bytes for each, in random order.

You need Rust and `curl`, and `make` and `g++` for the second kind: `label/build.sh`
downloads Stockfish's source and compiles it around `label/main.cpp`. From this folder:

```
cargo build --release
T=target/release/deep-train; D=../../../data; mkdir -p $D
HF=https://huggingface.co/datasets

# 1. Published positions: one suitable position in 9, at most 2,000 million. Nothing but
#    the result is stored. Join several files with `cat`; a file may be cut anywhere.
curl -sL $HF/xushawn/test80-bt4-relabel/resolve/main/test80-2024-01-jan-2tb7p.min-v2.v6.relabel-BT4-tf13tune-histfix.q.binpack \
  | $T binpack $D/t80 9 2000

# 2. DeepSalmon's searches, each from a position of the first kind: about 9M positions a
#    minute on 4 cores, 40 from each search. Scoring them by searches of depth 5 takes
#    about 2 minutes per million; depth 0 is Stockfish's bare evaluation, 300,000 a
#    second, which can't see what is about to be taken.
label/build.sh
(cd ../../.. && python3 -m nnue.training.deep_weights nets/deep_salmon_v3.npz data/now.bin)
$T search $D/search $D/now.bin 10 $D/t80
label/label 5 $D/search

#    `shallow` keeps about 5 positions from each of four times as many searches.
$T shallow $D/shallow $D/now.bin 30 $D/t80
label/label 0 $D/shallow

# 3. People's games
curl -L $HF/Lichess/chess-position-evaluations/resolve/main/data/data_0000.parquet -o $D/0.parquet
$T games $D/games $D/0.parquet

# 4. Train on any of them, with their shares of the samples, and turn the result into a
#    net the engine can load
$T train $D/new.bin --from $D/t80:0.8 --from $D/search:0.2 --millions 600
cd ../../.. && python3 -m nnue.training.deep_weights data/new.bin nets/deep_salmon_dev.npz
SALMON_DEEP_NET=nets/deep_salmon_dev.npz python3 DeepSalmon.py
```

`deep_salmon_v3.npz` was made in four runs, each on from the one before with `--start`
and the weights' `.floats` file, in about 8 hours of training on 4 cores:

| Run | Samples | Positions and their shares | Options |
|---|---|---|---|
| c1 | 400M, then 200M | 94M from searches (half), then 245M (80%); the rest from 1,200M published | king zones all alike |
| g1 | 600M | 251M from searches (70%), 1,200M published (30%) | `--result 0.1 --rate 0.003 --batch 8192` |
| h1 | 2,200M | the same 251M (40%), 137M from shallow searches with g1 (25%), 41M odd ones (5%), 1,200M published (30%) | `--result 0.1 --rate 0.003 --batch 16384` |
| h2, which is v3 | 4,400M | the same (33%, 19%, 4%, 26%), 126M from shallow searches with h1 (18%) | as h1 |

All positions from searches were scored by Stockfish's bare evaluation (`label 0`). The
published ones are two sets, one of `t80` as above and one of four files of
[vondele/master-binpacks_relabel](https://huggingface.co/datasets/vondele/master-binpacks_relabel).
The odd ones are from searches begun after a few random moves and then winning captures.
They didn't help, so this program can't make them.

Longer runs helped most. With a large batch the rate can be higher.

The defaults for `--batch` (4096) and `--rate` (0.004) matter: after 20M samples they
gave an error of 0.0107 on searches, against 0.0183 for batches of 16,384 at 0.001.

Each output folder must be new. `--result 0.2` makes the game's result a fifth of the
target, where it is known. `compare` measures networks on a folder: their errors, and how
large their evaluations are. The search's margins assume the size they have now (`SCALE`
in `train.rs`).

More positions from searches have helped every time so far, best made with the newest
net, as long as they come from ever more games. With the same ones again and again, a
network learns them by heart.

`train` reports the mean squared error in expected results on positions it held out, the
last 131,072 of each folder. They are from the same searches as the rest, so that error
can fall while the network only learns by heart: `compare` it on a folder made on its own.
A lower error there has usually meant a stronger engine; a lower error on games alone has
not. Only a match decides (`tools/match`): commit a net as the
next `nets/deep_salmon_vN.npz` if it beats the current one, and update `_DEFAULT_NET` in
`DeepSalmon.py` and `nets/README.md`.

`target-cpu=native` (`.cargo/config.toml`) makes training much faster, but the program
then runs only on the kind of machine it was built on.
