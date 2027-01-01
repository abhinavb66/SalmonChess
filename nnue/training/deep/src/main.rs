//Trains DeepSalmon's network (nnue/valuenet.py). Its steps are described in
//nnue/training/deep/README.md:
//
//  deep-train games <out dir> <parquet file>...      positions from people's games
//  deep-train search <out dir> <weights> <minutes> <dir>...   positions from DeepSalmon's
//                                                    searches, for label/ to score. They
//                                                    start from the positions in <dir>
//  deep-train shallow ...                            the same from many more, shallower ones
//  deep-train binpack <out dir> <one in> <millions>  Stockfish's published positions, on stdin
//  deep-train train <weights out> --from <dir>[:share]... [--millions 600] [--result 0]
//      [--rate 0.004] [--batch 4096] [--start <weights>]
//  deep-train compare <dir> <weights>...             their errors and average size

//The searches and the inference are the engine's own.
#[allow(dead_code)]
#[path = "../../../../rust/src/ab.rs"]
mod ab;
#[allow(dead_code)]
#[path = "../../../../rust/src/classic.rs"]
mod classic;
#[allow(dead_code)]
#[path = "../../../../rust/src/deep.rs"]
mod deep;
#[allow(dead_code)]
#[path = "../../../../rust/src/mcts.rs"]
mod mcts;
#[allow(dead_code)]
#[path = "../../../../rust/src/net.rs"]
mod net;
#[allow(dead_code)]
#[path = "../../../../rust/src/uci.rs"]
mod uci;
#[allow(dead_code)]
#[path = "../../../../rust/src/valuenet.rs"]
mod valuenet;

mod binpack;
mod data;
mod games;
mod kernels;
mod search;
mod train;
mod weights;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(|a| a.as_str()).collect();
    match args[..] {
        ["games", out, ref files @ ..] if !files.is_empty() => games::convert(out, files),
        [kind @ ("search" | "shallow"), out, weights, minutes, ref roots @ ..] if !roots.is_empty() => {
            let kind = if kind == "search" { search::NORMAL } else { search::SHALLOW };
            search::collect(kind, out, weights, minutes.parse().expect("minutes"), roots)
        }
        ["binpack", out, one_in, millions] => binpack::convert_stream(
            out, one_in.parse().expect("one in"), millions.parse().expect("millions"),
        ),
        ["compare", dir, ref paths @ ..] => train::compare(dir, paths),
        ["train", out, ref options @ ..] => train::train(out, &train::Options::parse(options)),
        _ => {
            eprintln!("usage: deep-train games|search|shallow|binpack|train|compare ... (see README.md)");
            std::process::exit(2);
        }
    }
}
