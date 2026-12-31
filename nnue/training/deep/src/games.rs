//Positions from people's games: Lichess's public evaluations (CC0), as published in
//https://huggingface.co/datasets/Lichess/chess-position-evaluations

use std::fs::File;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::thread;

use arrow_array::cast::AsArray;
use arrow_array::types::{Int16Type, Int8Type, UInt8Type};
use arrow_array::Array;
use cozy_chess::Board;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::data::{find_move, is_quiet, value_of, Position, Writer, UNKNOWN};

const MIN_DEPTH: u8 = 14;
const MATE: i32 = 3000;                 //centipawns that stand for mate

//One evaluated line. A position has several rows in a row, the best line of an
//evaluation first.
struct Row {
    fen: String,
    depth: u8,
    score: i32,                 //from White's view
    best: String,
}

fn keep(row: &Row) -> Option<Position> {
    if row.depth < MIN_DEPTH {
        return None;
    }
    let board = Board::from_fen(&format!("{} 0 1", row.fen), false).ok()?;
    let best = find_move(&board, &row.best)?;
    let white = board.side_to_move() == cozy_chess::Color::White;
    let score = if white { row.score } else { -row.score };
    is_quiet(&board, best).then(|| Position::from_board(&board, value_of(score), UNKNOWN))
}

pub fn convert(out: &str, files: &[&str]) {
    let writer = Writer::create(out);
    for &path in files {
        let open = || ParquetRecordBatchReaderBuilder::try_new(File::open(path).unwrap()).unwrap();
        let groups = open().metadata().num_row_groups();
        let (next, seen, kept) = (AtomicUsize::new(0), AtomicU64::new(0), AtomicU64::new(0));
        thread::scope(|s| {
            for _ in 0..thread::available_parallelism().unwrap().get() {
                s.spawn(|| loop {
                    let group = next.fetch_add(1, Relaxed);
                    if group >= groups {
                        break;
                    }
                    let mut found = Vec::new();
                    let mut finish = |row: Option<Row>| {
                        seen.fetch_add(row.is_some() as u64, Relaxed);
                        found.extend(row.as_ref().and_then(keep));
                    };
                    let mut deepest: Option<Row> = None;
                    for batch in open().with_row_groups(vec![group]).build().unwrap() {
                        let batch = batch.unwrap();
                        let column = |name| batch.column_by_name(name).expect(name);
                        let (fens, lines) =
                            (column("fen").as_string::<i32>(), column("line").as_string::<i32>());
                        let depths = column("depth").as_primitive::<UInt8Type>();
                        let cps = column("cp").as_primitive::<Int16Type>();
                        let mates = column("mate").as_primitive::<Int8Type>();
                        for i in 0..batch.num_rows() {
                            let (fen, depth) = (fens.value(i), depths.value(i));
                            let same = deepest.as_ref().is_some_and(|row| row.fen == fen);
                            if same && deepest.as_ref().is_some_and(|row| row.depth >= depth) {
                                continue;
                            }
                            let score = match (cps.is_valid(i), mates.is_valid(i)) {
                                (true, _) => cps.value(i) as i32,
                                (_, true) => MATE * (mates.value(i) as i32).signum(),
                                _ => continue,
                            };
                            let best = lines.value(i).split(' ').next().unwrap_or("").to_string();
                            let row = Row { fen: fen.to_string(), depth, score, best };
                            let last = deepest.replace(row);
                            if !same {
                                finish(last);
                            }
                        }
                    }
                    finish(deepest.take());
                    kept.fetch_add(found.len() as u64, Relaxed);
                    let mut pen = writer.pen(group as u64);
                    found.into_iter().for_each(|position| pen.write(position));
                });
            }
        });
        println!("{path}: kept {} of {} positions", kept.into_inner(), seen.into_inner());
    }
    writer.finish();
}
