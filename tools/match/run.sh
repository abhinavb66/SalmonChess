#!/usr/bin/env bash
#Plays two versions of DeepSalmon against each other, one game per core:
#
#  tools/match/run.sh <old checkout> <old weights> <new checkout> <new weights> <ms a move> <max games>
#
#Weights are the plain files that `python3 -m nnue.training.deep_weights` makes from
#nets/*.npz. Stops early when the result is clear (SPRT, 0 against +10 Elo; two more
#arguments change the bounds). MATCH_DIR (default data/match) holds the build, MATCH_THREADS limits
#the cores used.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir=${MATCH_DIR:-$here/../../data/match}
[ $# -ge 6 ] || { sed -n '2,11s/^#//p' "$0"; exit 2; }

side() {        #name, checkout
    mkdir -p "$dir/$1/src"
    printf '[package]\nname = "%s"\nversion = "0.1.0"\nedition = "2021"\n[dependencies]\ncozy-chess = "0.3.4"\n' "$1" > "$dir/$1/Cargo.toml"
    for f in ab classic deep mcts net uci valuenet; do
        cmp -s "$2/rust/src/$f.rs" "$dir/$1/src/$f.rs" || cp "$2/rust/src/$f.rs" "$dir/$1/src/"
    done
    for f in "$2/nnue/training/deep/src/weights.rs:weights" "$here/side.rs:lib"; do
        cmp -s "${f%:*}" "$dir/$1/src/${f##*:}.rs" || cp "${f%:*}" "$dir/$1/src/${f##*:}.rs"
    done
}
mkdir -p "$dir/src"
side old "$1"
side new "$3"
cp "$here/Cargo.toml" "$dir/"
cp "$here/src/main.rs" "$dir/src/"
#as the engine is built
config=$here/../../rust/.cargo/config.toml
(cd "$dir" && cargo build --release --quiet --config "$config")
#A copy, so that the next build can't disturb a match that is still running.
bin=$(mktemp "$dir/match-XXXXXX")
trap 'rm -f "$bin"' EXIT
cp "$dir/target/release/match" "$bin" && chmod +x "$bin"
"$bin" "$2" "$4" "${@:5}"
