//Positions published by the Stockfish team and contributors, in their "binpack"
//format, read from standard input. Only files whose scores are expected results
//(`.q` in their names, by a Leela network) will do.

use std::io::{self, BufRead};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::sync_channel;
use std::sync::Mutex;
use std::thread;
use std::time::SystemTime;

use sfbinpack::chess::color::Color;
use sfbinpack::chess::piece::Piece;
use sfbinpack::chess::piecetype::PieceType;
use sfbinpack::chess::r#move::MoveType;
use sfbinpack::{parse_chunk, TrainingDataEntry};

use crate::data::{Position, Rng, Writer, CERTAIN};

const MAGIC: &[u8] = b"BINP";
const MIN_PLY: u16 = 16;
const PIECES: [PieceType; 6] = [
    PieceType::Pawn, PieceType::Knight, PieceType::Bishop, PieceType::Rook, PieceType::Queen,
    PieceType::King,
];

//Leaves out what the network is never asked about, as data::is_quiet does, and marked
//positions, whose score is out of range.
fn keep(e: &TrainingDataEntry) -> bool {
    let quiet = match e.mv.mtype() {
        MoveType::Normal => e.pos.piece_at(e.mv.to()) == Piece::NONE,
        MoveType::Castle => true,
        _ => false,
    };
    quiet && e.ply >= MIN_PLY && e.score.unsigned_abs() as f32 <= CERTAIN
        && !e.pos.is_checked(e.pos.side_to_move())
}

fn convert(e: &TrainingDataEntry) -> Position {
    let white = e.pos.side_to_move() == Color::White;
    let sides = if white { [Color::White, Color::Black] } else { [Color::Black, Color::White] };
    let sets = sides.map(|c| PIECES.map(|p| e.pos.pieces_bb_color(c, p).bits()));
    Position::new(sets, white, e.score, e.result as i8)
}

//The next block's contents. A stream may be made of pieces cut from files anywhere: this
//skips to the start of a block first, leaves out a block that was cut short (the start of
//another turns up inside it), and ends quietly in the middle of one.
fn next_block(input: &mut impl BufRead) -> Option<Vec<u8>> {
    loop {
        let mut last = [0u8; 4];
        while last != MAGIC {
            let mut byte = [0];
            input.read_exact(&mut byte).ok()?;
            last.rotate_left(1);
            last[3] = byte[0];
        }
        let mut size = [0; 4];
        input.read_exact(&mut size).ok()?;
        let size = u32::from_le_bytes(size) as usize;
        if size > 100 << 20 {
            continue;                   //the four letters occurred by chance
        }
        let mut block = vec![0; size];
        input.read_exact(&mut block).ok()?;
        if !block.windows(4).any(|w| w == MAGIC) {
            return Some(block);
        }
    }
}

//Keeps one suitable position in `one_in`, up to `millions` of them.
pub fn convert_stream(out: &str, one_in: u64, millions: f64) {
    let writer = Writer::create(out);
    let (seen, fit, kept) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    let most = (millions * 1e6) as u64;
    let seed = SystemTime::UNIX_EPOCH.elapsed().unwrap().as_nanos() as u64;
    let (send, receive) = sync_channel::<Vec<u8>>(16);
    let receive = Mutex::new(receive);
    thread::scope(|s| {
        for i in 0..thread::available_parallelism().unwrap().get() as u64 {
            let (writer, receive, seen, fit, kept) = (&writer, &receive, &seen, &fit, &kept);
            s.spawn(move || {
                let mut pen = writer.pen(seed ^ (i << 56));
                let mut rng = Rng(seed ^ (i << 48));
                loop {
                    let Ok(block) = receive.lock().unwrap().recv() else { return };
                    let entries = parse_chunk(&block);
                    let mut counts = [0; 2];
                    for e in entries.iter().filter(|e| keep(e)) {
                        counts[0] += 1;
                        if rng.below(one_in) == 0 {
                            pen.write(convert(e));
                            counts[1] += 1;
                        }
                    }
                    seen.fetch_add(entries.len() as u64, Relaxed);
                    fit.fetch_add(counts[0], Relaxed);
                    kept.fetch_add(counts[1], Relaxed);
                }
            });
        }
        let mut input = io::BufReader::with_capacity(1 << 20, io::stdin().lock());
        while kept.load(Relaxed) < most {
            match next_block(&mut input) {
                Some(block) => send.send(block).unwrap(),
                None => break,
            }
        }
        drop(send);
    });
    println!(
        "{} positions, {} suitable, kept {}",
        seen.into_inner(), fit.into_inner(), kept.into_inner()
    );
    writer.finish();
}

#[cfg(test)]
mod tests {
    use super::*;
    use sfbinpack::chess::position::Position as Theirs;

    #[test]
    fn converts_like_a_board() {
        for fen in ["r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
                    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1"] {
            let mut e = parse_nothing();
            e.pos = Theirs::from_fen(fen).unwrap();
            (e.score, e.result) = (-1234, 1);
            assert_eq!(convert(&e), Position::from_board(&fen.parse().unwrap(), -1234, 1));
        }
    }

    //Downloads cut short and joined: the block that was cut must not come back filled up
    //with the next file.
    #[test]
    fn leaves_out_a_block_cut_short() {
        let block = |byte: u8| [MAGIC, &1000u32.to_le_bytes(), &[byte; 1000]].concat();
        let cut = block(2)[..600].to_vec();
        let stream = [block(1), cut, block(3), block(4), block(5)].concat();
        let mut input = &stream[..];
        let blocks: Vec<_> = std::iter::from_fn(|| next_block(&mut input)).collect();
        assert!(blocks.iter().all(|b| b.iter().all(|x| *x == b[0])));
        assert_eq!((blocks[0][0], blocks.last().unwrap()[0]), (1, 5));
    }

    fn parse_nothing() -> TrainingDataEntry {
        use sfbinpack::chess::{coords::Square, r#move::Move};
        let mv = Move::new(Square::new(8), Square::new(16), MoveType::Normal, Piece::none());
        TrainingDataEntry { pos: Theirs::new(), mv, score: 0, ply: 20, result: 0 }
    }
}
