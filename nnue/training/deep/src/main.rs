//Trains DeepSalmon's network (nnue/valuenet.py). Its steps are described in
//nnue/training/deep/README.md:
//
//  deep-train games <out dir> <parquet file>...      positions from people's games
//  deep-train search <out dir> <weights> <minutes>   positions from DeepSalmon's searches
//  deep-train binpack <out dir> <one in> <millions>  Stockfish's published positions, on stdin
//  deep-train train <weights out> --from <dir>[:share]... [--millions 600] [--result 0]
//      [--rate 0.001] [--start <weights>]
//  deep-train sizes <dir> <weights>...               average size of their evaluations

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
        ["search", out, weights, minutes] => {
            search::collect(out, weights, minutes.parse().expect("minutes"))
        }
        ["binpack", out, one_in, millions] => binpack::convert_stream(
            out, one_in.parse().expect("one in"), millions.parse().expect("millions"),
        ),
        ["sizes", dir, ref paths @ ..] => train::sizes(dir, paths),
        ["train", out, ref options @ ..] => train::train(out, &train::Options::parse(options)),
        _ => {
            eprintln!("usage: deep-train games|search|binpack|train|sizes ... (see README.md)");
            std::process::exit(2);
        }
    }
}
