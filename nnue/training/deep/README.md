# Training DeepSalmon's network

DeepSalmon plays a small network of its own (`nnue/valuenet.py`), trained by this Rust
program on a CPU. It learns from two kinds of positions:

- **People's games**, from Lichess's public evaluations (CC0): realistic and deeply
  analysed.
- **DeepSalmon's own searches**, labelled by a depth-5 Stockfish search. A search spends
  much of its time in lopsided positions that people's games hardly ever contain, and a
  network that has never seen them plays badly however well it scores on games.

Both keep only quiet positions: not in check, and the best move is no capture or
promotion.

You need Rust, Stockfish (`STOCKFISH_PATH`, default `/usr/games/stockfish`) and about
40 GB of disk. From this folder:

```
cargo build --release
T=target/release/deep-train

# 1. People's games: 13 of the 20 files of about 2.2 GB, or as many as you like
mkdir -p ../../../data && cd ../../../data
for i in $(seq -w 0 12); do
  curl -LO https://huggingface.co/datasets/Lichess/chess-position-evaluations/resolve/main/data/data_00$i.parquet
done
cd - && $T games ../../../data/games ../../../data/data_*.parquet

# 2. DeepSalmon's searches, here for an hour. The folder must be new.
(cd ../../.. && python3 -m nnue.training.deep_weights nets/deep_salmon_v2.npz data/now.bin)
$T search ../../../data/search ../../../data/now.bin 60

# 3. Train, and turn the result into a net the engine can load
$T train ../../../data/new.bin --games ../../../data/games --search ../../../data/search
cd ../../.. && python3 -m nnue.training.deep_weights data/new.bin nets/deep_salmon_dev.npz
SALMON_DEEP_NET=nets/deep_salmon_dev.npz python3 DeepSalmon.py
```

More positions from searches have helped every time so far, best made with the newest
net. To train on several folders of them, join their `inputs.bin` files with `cat`, and
their `scores.bin` files in the same order.

`train` reports the mean squared error in winning chances on positions it held out, the
last 262,144 of each folder. A lower error on searches has usually meant a stronger
engine; a lower error on games alone has not. Only a match decides: commit a net as the
next `nets/deep_salmon_vN.npz` if it beats the current one, and update `_DEFAULT_NET` in
`DeepSalmon.py` and `nets/README.md`.

`target-cpu=native` (`.cargo/config.toml`) makes training much faster, but the program
then runs only on the kind of machine it was built on.
