//DeepSalmon's search: principal variation search that spends its time unevenly.
//Unlike ab.rs it does not give every move the same depth. nnue/deep.py mirrors it.
//With `selective` off nothing is skipped or cut short, so a score is exactly
//that of the plain search in ab.rs (test_deep.py).

use std::time::{Duration, Instant};

use cozy_chess::{
    get_bishop_moves, get_king_moves, get_knight_moves, get_pawn_attacks, get_rook_moves, BitBoard,
    Board, BoardBuilder, Color, Move, Piece, Square,
};

use crate::ab::{piece_value, Evaluator, Iteration, SearchResult};
use crate::mcts::{repeated_positions, SeenSet};
use crate::uci;

//Scores are 16-bit in the table, so mates count from here inside the search and
//are converted to the other engines' scale (OUTER_MATE) on the way out.
const MATE: i32 = 32_000;
const MATE_THRESHOLD: i32 = MATE - 1000;
const INF: i32 = 32_001;
const NONE: i32 = 32_002;
const EVAL_LIMIT: i32 = 20_000;
const NO_BOUND: i32 = 32_500;            //above any score: as an upper bound it proves nothing
const OUTER_MATE: i32 = 1_000_000;
const MAX_PLY: usize = 200;
//Nodes between looks at the clock.
const CLOCK_NODES: u64 = 512;

fn outer_score(score: i32) -> i32 {
    match score {
        s if s >= MATE_THRESHOLD => OUTER_MATE - (MATE - s),
        s if s <= -MATE_THRESHOLD => -OUTER_MATE + (MATE + s),
        s => s,
    }
}

//A move in 16 bits; 0, which is no move, means none.
fn pack(mv: Move) -> u16 {
    let promotion = mv.promotion.map_or(0, |p| p as u16);
    mv.from as u16 | (mv.to as u16) << 6 | promotion << 12
}

fn unpack(mv: u16) -> Option<Move> {
    let square = |i: u16| Square::index(i as usize & 63);
    let promotion = match mv >> 12 {
        0 => None,
        p => Some(Piece::index(p as usize)),
    };
    (mv != 0).then(|| Move { from: square(mv), to: square(mv >> 6), promotion })
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Bound {
    None,                   //an empty entry
    Lower,
    Upper,
    Exact,
}

impl Bound {
    //Whether a score of this kind settles a search with this window.
    fn proves(self, value: i32, alpha: i32, beta: i32) -> bool {
        match self {
            Bound::Exact => true,
            Bound::Lower => value >= beta,
            Bound::Upper => value <= alpha,
            Bound::None => false,
        }
    }
}

#[derive(Clone, Copy)]
struct Entry {
    key: u32,               //the half of the hash that doesn't choose the bucket
    value: i16,
    eval: i16,
    mv: u16,
    depth: u8,
    age: u8,                //x 4, + the bound
}

impl Entry {
    fn bound(&self) -> Bound {
        [Bound::None, Bound::Lower, Bound::Upper, Bound::Exact][self.age as usize & 3]
    }
}

const WAYS: usize = 5;

//As large as a cache line, so that looking a position up waits for memory once.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Bucket([Entry; WAYS]);

//A list of a fixed size, all zeros at first. On Linux it asks for large pages: looking
//up where a small one is takes about as long as reading it.
pub struct Large<T: Copy> {
    start: std::ptr::NonNull<T>,
    layout: std::alloc::Layout,
}

//Safety: it owns its memory, like a Box.
unsafe impl<T: Copy + Send> Send for Large<T> {}
unsafe impl<T: Copy + Sync> Sync for Large<T> {}

impl<T: Copy> Large<T> {
    //Safety: `count` isn't 0, and a T of zeros is valid.
    pub unsafe fn zeros(count: usize) -> Self {
        const LARGE_PAGE: usize = 2 << 20;
        let size = count * std::mem::size_of::<T>();
        let layout = std::alloc::Layout::from_size_align(size, LARGE_PAGE).unwrap();
        let memory = std::alloc::alloc(layout);
        let Some(start) = std::ptr::NonNull::new(memory as *mut T) else {
            std::alloc::handle_alloc_error(layout)
        };
        //It has to come before the first write, and it doesn't matter if it isn't taken.
        #[cfg(target_os = "linux")]
        {
            extern "C" {
                fn madvise(start: *mut u8, size: usize, advice: i32) -> i32;
            }
            const MADV_HUGEPAGE: i32 = 14;
            madvise(memory, size, MADV_HUGEPAGE);
        }
        start.write_bytes(0, count);
        Large { start, layout }
    }
}

impl<T: Copy> Drop for Large<T> {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.start.as_ptr() as *mut u8, self.layout) }
    }
}

impl<T: Copy> std::ops::Deref for Large<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        let count = self.layout.size() / std::mem::size_of::<T>();
        unsafe { std::slice::from_raw_parts(self.start.as_ptr(), count) }
    }
}

impl<T: Copy> std::ops::DerefMut for Large<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        let count = self.layout.size() / std::mem::size_of::<T>();
        unsafe { std::slice::from_raw_parts_mut(self.start.as_ptr(), count) }
    }
}

//What each man adds to a position's hash, to work out the hash after a move without making
//it. Only used to load a table entry early, so nothing goes wrong where it doesn't hold:
//castling, en passant, and moves that take castling rights away.
struct Keys {
    men: [[[u64; 64]; 6]; 2],
    turn: u64,
}

impl Keys {
    fn new() -> Box<Keys> {
        //the hash of a board with only these men, if it is possible
        let hash = |men: &[(Color, Piece, Square)], side: Color| {
            let mut builder = BoardBuilder::empty();
            builder.side_to_move = side;
            for &(color, piece, square) in men {
                *builder.square_mut(square) = Some((piece, color));
            }
            builder.build().ok().map(|board| board.hash())
        };
        let changes = |with: &[_], without: &[_]| {
            Color::ALL.into_iter().find_map(|side| Some(hash(with, side)? ^ hash(without, side)?))
        };
        let mut keys = Box::new(Keys { men: [[[0; 64]; 6]; 2], turn: 0 });
        for color in Color::ALL {
            let king = |square| (color, Piece::King, square);
            let other = |square| (!color, Piece::King, square);
            for square in Square::ALL {
                for piece in Piece::ALL {
                    let key = Square::ALL.into_iter().filter(|&to| to != square).find_map(|to| {
                        if piece == Piece::King {       //a board has one, so relative to a1
                            changes(&[king(square), other(to)], &[king(Square::A1), other(to)])
                        } else {
                            let home = [Square::A1, Square::H1].into_iter().find(|&s| s != square && s != to)?;
                            let kings = [king(home), other(to)];
                            changes(&[kings[0], kings[1], (color, piece, square)], &kings)
                        }
                    });
                    keys.men[color as usize][piece as usize][square as usize] = key.unwrap_or(0);
                }
            }
        }
        let kings = [(Color::White, Piece::King, Square::A1), (Color::Black, Piece::King, Square::H8)];
        keys.turn = hash(&kings, Color::White).unwrap() ^ hash(&kings, Color::Black).unwrap();
        keys
    }

    fn after(&self, board: &Board, mv: Move) -> u64 {
        let Some(piece) = board.piece_on(mv.from) else { return 0 };
        let side = board.side_to_move() as usize;
        let man = |side: usize, piece: Piece, square: Square| self.men[side][piece as usize][square as usize];
        board.hash_without_ep() ^ self.turn ^ man(side, piece, mv.from)
            ^ man(side, mv.promotion.unwrap_or(piece), mv.to)
            ^ board.piece_on(mv.to).map_or(0, |taken| man(1 - side, taken, mv.to))
    }
}

//A fixed-size table of positions that is kept from one turn to the next. A full
//bucket loses its shallowest entry, counting each turn of age as some depth.
struct Table {
    buckets: Large<Bucket>,
    age: u8,                //of 64, x 4
}

impl Table {
    fn new(mb: usize) -> Self {
        let count = (mb.max(1) << 20) / std::mem::size_of::<Bucket>();
        //Safety: it isn't 0, and an Entry of zeros is an empty one.
        Table { buckets: unsafe { Large::zeros(1 << count.ilog2()) }, age: 0 }
    }

    fn next_turn(&mut self) {
        self.age = self.age.wrapping_add(4);
    }

    fn bucket(&self, key: u64) -> usize {
        key as usize & (self.buckets.len() - 1)
    }

    //Starts loading a position's bucket.
    #[inline(always)]
    fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            _mm_prefetch(self.buckets.as_ptr().add(self.bucket(key)) as *const i8, _MM_HINT_T0);
        }
    }

    fn get(&self, key: u64) -> Option<Entry> {
        let half = (key >> 32) as u32;
        self.buckets[self.bucket(key)].0.iter().find(|e| e.key == half && e.age & 3 != 0).copied()
    }

    fn store(&mut self, key: u64, depth: i32, value: i32, eval: i32, mv: u16, bound: Bound) {
        let (i, age, half) = (self.bucket(key), self.age, (key >> 32) as u32);
        let bucket = &mut self.buckets[i].0;
        let mut entry = Entry {
            key: half, value: value as i16, eval: eval as i16, mv, depth: depth.min(255) as u8,
            age: age | bound as u8,
        };
        if let Some(old) = bucket.iter_mut().find(|e| e.key == half && e.age & 3 != 0) {
            if entry.mv == 0 {
                entry.mv = old.mv;
            }
            if bound == Bound::Exact || old.age & !3 != age || depth + 3 >= old.depth as i32 {
                *old = entry;
            }
            return;
        }
        let worth = |e: &Entry| {
            if e.age & 3 == 0 {
                i32::MIN
            } else {
                e.depth as i32 - 2 * (age.wrapping_sub(e.age & !3) as i32)
            }
        };
        *bucket.iter_mut().min_by_key(|e| worth(e)).unwrap() = entry;
    }
}

fn table_score(score: i32, ply: usize) -> i32 {
    match score {
        s if s >= MATE_THRESHOLD => s + ply as i32,
        s if s <= -MATE_THRESHOLD => s - ply as i32,
        s => s,
    }
}

fn search_score(score: i32, ply: usize) -> i32 {
    match score {
        s if s >= MATE_THRESHOLD => s - ply as i32,
        s if s <= -MATE_THRESHOLD => s + ply as i32,
        s => s,
    }
}

const HISTORY_LIMIT: i32 = 16_384;

//Moves a history score towards +-HISTORY_LIMIT, less the closer it already is.
fn nudge(slot: &mut i16, bonus: i32) {
    *slot += (bonus - *slot as i32 * bonus.abs() / HISTORY_LIMIT) as i16;
}

type PieceTo = [[i16; 64]; 6];

const CORRECTIONS: usize = 1 << 14;

//The first plies, whose quiet moves have a history of their own as well
const EARLY: usize = 4;

//What earlier searches learned about moves, for ordering. Kept between turns.
struct Memory {
    quiet: [[[[i16; 64]; 64]; 4]; 2],   //[side][risk][from][to]
    early: [[[i16; 64]; 64]; EARLY],    //[ply][from][to], of this turn only
    follow: [[[PieceTo; 64]; 6]; 2],    //[one or two plies ago][its piece][its to]
    correction: [[[i16; CORRECTIONS]; 3]; 2],
    line_correction: [[PieceTo; 64]; 6],    //by the last two moves
}

fn mix(bits: u64) -> u64 {
    let x = (bits ^ (bits >> 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^ (x >> 29)
}

//Which correction entries a position uses.
fn correction_keys(board: &Board) -> [usize; 3] {
    let pawns = board.pieces(Piece::Pawn);
    let key = |a: u64, b: u64| (mix(mix(a).wrapping_add(b)) >> 50) as usize;
    let men = |c: Color| {
        let own = board.colors(c) & !pawns;
        let heavy = board.pieces(Piece::Rook) | board.pieces(Piece::Queen) | board.pieces(Piece::King);
        let odd = board.pieces(Piece::Knight) | board.pieces(Piece::Queen);
        mix(mix((own & heavy).0).wrapping_add((own & odd).0)).wrapping_add(own.0)
    };
    [
        key((pawns & board.colors(Color::White)).0, (pawns & board.colors(Color::Black)).0),
        key(men(Color::White), 1),
        key(men(Color::Black), 2),
    ]
}

struct Moves {
    moves: [Move; 218],
    scores: [i32; 218],
    len: usize,
}

const NO_MOVE: Move = Move { from: Square::A1, to: Square::A1, promotion: None };

impl Moves {
    fn new() -> Self {
        Moves { moves: [NO_MOVE; 218], scores: [0; 218], len: 0 }
    }

    fn push(&mut self, mv: Move, score: i32) {
        self.moves[self.len] = mv;
        self.scores[self.len] = score;
        self.len += 1;
    }

    fn list(&self) -> &[Move] {
        &self.moves[..self.len]
    }

    //Takes out the best move, the first of equals. The last move fills its place.
    fn take_best(&mut self) -> Option<(Move, i32)> {
        if self.len == 0 {
            return None;
        }
        //The score and the place in one number, so that several are compared at a time. That
        //leaves a score 24 bits.
        let keys = self.scores[..self.len].iter().zip(0..);
        let key = keys.fold(i32::MIN, |top, (score, i)| top.max(score * 256 + 255 - i));
        let (best, top) = ((255 - (key & 255)) as usize, key >> 8);
        let mv = self.moves[best];
        self.len -= 1;
        self.moves[best] = self.moves[self.len];
        self.scores[best] = self.scores[self.len];
        Some((mv, top))
    }
}

//One step of the line being searched.
struct Step<S> {
    board: Board,
    state: S,                   //evaluation state, filled in when first needed
    ready: bool,                //whether it is
    mv: Option<Move>,           //the move that led here; None for a null move
    moved: Option<(Piece, Square)>, //what it moved, and where to
    eval: i32,                  //static evaluation, NONE in check
    excluded: u16,              //move left out while testing whether it is the only good one
    killers: [u16; 2],
    danger: BitBoard,           //the squares the opponent attacks
    reduced: i32,               //how many plies less than usual this is being searched
    cutoffs: u32,               //how many positions here had one, since two plies up began
    //Moves still to try, by stage: first the table's, then captures and
    //promotions, killers and other quiet moves, and last the losing captures.
    stage: Stage,
    first: u16,
    noisy: Moves,
    quiet: Moves,
    losing: Moves,
    tried: Moves,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    First,
    Generate,
    Noisy,
    ScoreQuiets,
    Quiet,
    Losing,
}

pub struct Engine {
    table: Table,
    keys: Box<Keys>,
    memory: Box<Memory>,
    reductions: Box<[[i32; 64]; 64]>,
    selective: bool,
}

impl Engine {
    pub fn new(table_mb: usize, selective: bool) -> Self {
        let mut reductions = Box::new([[0; 64]; 64]);
        for depth in 1..64 {
            for i in 1..64 {
                let r = 0.8 + (depth as f64).ln() * (i as f64).ln() / 2.3;
                reductions[depth][i] = (r * 1024.0) as i32;
            }
        }
        Engine {
            table: Table::new(table_mb),
            keys: Keys::new(),
            memory: Box::new(Memory {
                quiet: [[[[0; 64]; 64]; 4]; 2],
                early: [[[0; 64]; 64]; EARLY],
                follow: [[[[[0; 64]; 6]; 64]; 6]; 2],
                correction: [[[0; CORRECTIONS]; 3]; 2],
                line_correction: [[[[0; 64]; 6]; 64]; 6],
            }),
            reductions,
            selective,
        }
    }
}

struct Search<'a, E: Evaluator> {
    eval: &'a E,
    engine: &'a mut Engine,
    line: Vec<Step<E::State>>,
    path: Vec<u64>,             //hashes of the positions above the current one
    repeated: SeenSet,          //game positions that already occurred twice
    nodes: u64,
    deadline: Option<Instant>,
    stopped: bool,
    best: Option<(Move, i32)>,  //of the root
    fresh: bool,                //whether it is from the depth being searched
}

//Castling, by the king taking its own rook, is not one.
#[inline(always)]
fn is_capture(board: &Board, mv: Move) -> bool {
    board.colors(!board.side_to_move()).has(mv.to)
        || mv.from.file() != mv.to.file() && !board.occupied().has(mv.to)
            && board.pieces(Piece::Pawn).has(mv.from)
}

#[inline(always)]
fn is_quiet(board: &Board, mv: Move) -> bool {
    mv.promotion.is_none() && !is_capture(board, mv)
}

//En passant has an empty destination; its victim is a pawn.
fn victim(board: &Board, mv: Move) -> Piece {
    board.piece_on(mv.to).unwrap_or(Piece::Pawn)
}

fn noisy_gain(board: &Board, mv: Move) -> i32 {
    let gain = if is_capture(board, mv) { piece_value(victim(board, mv)) } else { 0 };
    gain + mv.promotion.map_or(0, |p| piece_value(p) - piece_value(Piece::Pawn))
}

fn has_pieces(board: &Board) -> bool {
    let own = board.colors(board.side_to_move());
    !(own & !(board.pieces(Piece::Pawn) | board.pieces(Piece::King))).is_empty()
}

fn attackers(board: &Board, sq: Square, occupied: BitBoard) -> BitBoard {
    let queens = board.pieces(Piece::Queen);
    (get_pawn_attacks(sq, Color::Black) & board.colored_pieces(Color::White, Piece::Pawn))
        | (get_pawn_attacks(sq, Color::White) & board.colored_pieces(Color::Black, Piece::Pawn))
        | (get_knight_moves(sq) & board.pieces(Piece::Knight))
        | (get_king_moves(sq) & board.pieces(Piece::King))
        | (get_bishop_moves(sq, occupied) & (board.pieces(Piece::Bishop) | queens))
        | (get_rook_moves(sq, occupied) & (board.pieces(Piece::Rook) | queens))
}

//Every square the opponent of the side to move attacks
fn attacked(board: &Board) -> BitBoard {
    let (side, occupied) = (!board.side_to_move(), board.occupied());
    let mut all = BitBoard::EMPTY;
    for sq in board.colors(side) {
        all |= match board.piece_on(sq).unwrap() {
            Piece::Pawn => get_pawn_attacks(sq, side),
            Piece::Knight => get_knight_moves(sq),
            Piece::Bishop => get_bishop_moves(sq, occupied),
            Piece::Rook => get_rook_moves(sq, occupied),
            Piece::Queen => get_bishop_moves(sq, occupied) | get_rook_moves(sq, occupied),
            Piece::King => get_king_moves(sq),
        };
    }
    all
}

//Whether a move leaves an attacked square, and whether it goes to one
#[inline(always)]
fn risk(danger: BitBoard, mv: Move) -> usize {
    danger.has(mv.from) as usize * 2 + danger.has(mv.to) as usize
}

//Static exchange evaluation: does `mv`, followed by the best series of captures
//on its square by either side, win at least `threshold`? Pins are ignored.
pub fn see_ge(board: &Board, mv: Move, threshold: i32) -> bool {
    if uci::is_castling(board, mv) {
        return threshold <= 0;
    }
    let mut balance = noisy_gain(board, mv) - threshold;
    if balance < 0 {
        return false;
    }
    let mover = board.piece_on(mv.from).unwrap();
    balance -= piece_value(mv.promotion.unwrap_or(mover));
    if balance >= 0 {
        return true;
    }
    let mut occupied = (board.occupied() ^ mv.from.bitboard()) | mv.to.bitboard();
    if mover == Piece::Pawn && mv.from.file() != mv.to.file() && board.piece_on(mv.to).is_none() {
        occupied ^= Square::new(mv.to.file(), mv.from.rank()).bitboard();
    }
    let diagonal = board.pieces(Piece::Bishop) | board.pieces(Piece::Queen);
    let straight = board.pieces(Piece::Rook) | board.pieces(Piece::Queen);
    let mut left = attackers(board, mv.to, occupied) & occupied;
    let mut side = !board.side_to_move();
    //`balance` is from the view of whoever just captured; the side to capture is
    //losing the exchange if it stops now.
    loop {
        let own = left & board.colors(side);
        let Some(&piece) = Piece::ALL.iter().find(|&&p| !(own & board.pieces(p)).is_empty()) else {
            break;
        };
        occupied ^= (own & board.pieces(piece)).next_square().unwrap().bitboard();
        if matches!(piece, Piece::Pawn | Piece::Bishop | Piece::Queen) {
            left |= get_bishop_moves(mv.to, occupied) & diagonal;
        }
        if matches!(piece, Piece::Rook | Piece::Queen) {
            left |= get_rook_moves(mv.to, occupied) & straight;
        }
        left &= occupied;
        side = !side;
        balance = -balance - 1 - piece_value(piece);
        if balance >= 0 {
            //A king can't capture into an attack, so that capture didn't happen.
            if piece == Piece::King && !(left & board.colors(side)).is_empty() {
                side = !side;
            }
            break;
        }
    }
    side != board.side_to_move()
}

const FIRST: i32 = 1 << 22;
const NOISY: i32 = 1 << 21;
const KILLER: i32 = 1 << 20;
const LOSING: i32 = -(1 << 21);

impl<'a, E: Evaluator> Search<'a, E> {
    fn new(eval: &'a E, engine: &'a mut Engine, board: &Board, game: &[u64]) -> Self {
        let root = eval.root(board);
        let line = (0..MAX_PLY + 2)
            .map(|_| Step {
                board: board.clone(),
                state: root.clone(),
                ready: false,
                mv: None,
                moved: None,
                eval: NONE,
                excluded: 0,
                killers: [0; 2],
                danger: BitBoard::EMPTY,
                reduced: 0,
                cutoffs: 0,
                stage: Stage::First,
                first: 0,
                noisy: Moves::new(),
                quiet: Moves::new(),
                losing: Moves::new(),
                tried: Moves::new(),
            })
            .collect();
        let mut search = Search {
            eval,
            engine,
            line,
            path: Vec::with_capacity(MAX_PLY),
            repeated: repeated_positions(game),
            nodes: 0,
            deadline: None,
            stopped: false,
            best: None,
            fresh: false,
        };
        search.line[0].ready = true;
        search
    }

    //Counts a node, and now and then looks at the clock.
    fn tick(&mut self) {
        self.nodes += 1;
        if self.nodes % CLOCK_NODES == 0 {
            if let Some(deadline) = self.deadline {
                self.stopped |= Instant::now() >= deadline;
            }
        }
    }

    //The static evaluation, from the side to move's view. Evaluation states are
    //carried from the nearest step that has one.
    fn evaluate(&mut self, ply: usize) -> i32 {
        let from = (0..=ply).rev().find(|&i| self.line[i].ready).unwrap();
        for i in from + 1..=ply {
            let (above, here) = self.line.split_at_mut(i);
            let (above, here) = (&above[i - 1], &mut here[0]);
            match here.mv {
                Some(mv) => {
                    self.eval.advance(&above.state, &above.board, mv, &here.board, &mut here.state)
                }
                None => here.state.clone_from(&above.state),
            }
            here.ready = true;
        }
        let here = &self.line[ply];
        let score = self.eval.eval(&here.state, &here.board);
        score.clamp(-EVAL_LIMIT, EVAL_LIMIT)
    }

    //What the last two moves moved, and where to, as an index of `line_correction`.
    fn last_two(&self, ply: usize) -> Option<[usize; 4]> {
        let (piece, to) = self.line[ply].moved?;
        let (before, before_to) = self.line[ply.checked_sub(1)?].moved?;
        Some([piece as usize, to as usize, before as usize, before_to as usize])
    }

    //The evaluation as the search uses it: moved by what searches of similar
    //positions, or after the same two moves, found.
    fn adjusted(&self, ply: usize, raw: i32) -> i32 {
        if !self.engine.selective {
            return raw;
        }
        let board = &self.line[ply].board;
        let table = &self.engine.memory.correction[board.side_to_move() as usize];
        let keys = correction_keys(board);
        let mut errors: i32 = (0..3).map(|i| table[i][keys[i]] as i32).sum();
        if let Some([a, b, c, d]) = self.last_two(ply) {
            errors += self.engine.memory.line_correction[a][b][c][d] as i32;
        }
        (raw + errors / 260).clamp(-EVAL_LIMIT, EVAL_LIMIT)
    }

    fn learn_correction(&mut self, ply: usize, depth: i32, error: i32) {
        let board = &self.line[ply].board;
        let bonus = (error * depth * 4).clamp(-4096, 4096);
        let keys = correction_keys(board);
        let table = &mut self.engine.memory.correction[board.side_to_move() as usize];
        for i in 0..3 {
            nudge(&mut table[i][keys[i]], bonus);
        }
        if let Some([a, b, c, d]) = self.last_two(ply) {
            nudge(&mut self.engine.memory.line_correction[a][b][c][d], bonus);
        }
    }

    //Starts loading the table's entry for the position after a move.
    #[inline(always)]
    fn expect(&self, ply: usize, mv: Move) {
        self.engine.table.prefetch(self.engine.keys.after(&self.line[ply].board, mv));
    }

    fn play(&mut self, ply: usize, mv: Move) {
        let (above, below) = self.line.split_at_mut(ply + 1);
        let (here, next) = (&above[ply], &mut below[0]);
        next.board.clone_from(&here.board);
        next.board.play_unchecked(mv);
        self.engine.table.prefetch(next.board.hash());
        next.mv = Some(mv);
        next.moved = here.board.piece_on(mv.from).map(|p| (p, mv.to));
        next.ready = false;
    }

    //Drawn by the fifty-move rule or lack of material, given that the side to move
    //has a legal move.
    fn drawn(&self, ply: usize) -> bool {
        let board = &self.line[ply].board;
        board.halfmove_clock() >= 100 || uci::insufficient_material(board)
    }

    fn has_move(&self, ply: usize) -> bool {
        self.line[ply].board.generate_moves(|_| true)
    }

    fn repeats(&self, key: u64) -> bool {
        self.path.contains(&key) || self.repeated.contains(&key)
    }

    //What is known about a quiet move: its own record, and its record after the
    //last two moves.
    fn quiet_history(&self, ply: usize, mv: Move) -> i32 {
        let Step { board, danger, .. } = &self.line[ply];
        let memory = &self.engine.memory;
        let (side, from, to) = (board.side_to_move() as usize, mv.from as usize, mv.to as usize);
        let mut score = memory.quiet[side][risk(*danger, mv)][from][to] as i32;
        if ply < EARLY {
            score += 2 * memory.early[ply][from][to] as i32 / (1 + ply as i32);
        }
        let piece = board.piece_on(mv.from).unwrap();
        for back in 0..=ply.min(1) {
            if let Some((p, to)) = self.line[ply - back].moved {
                score += memory.follow[back][p as usize][to as usize][piece as usize]
                    [mv.to as usize] as i32;
            }
        }
        score
    }

    //Starts going through the moves of a position, `first` first.
    fn start_moves(&mut self, ply: usize, first: u16) {
        let here = &mut self.line[ply];
        here.stage = Stage::First;
        here.first = first;
        here.tried.len = 0;
    }

    fn generate(&mut self, ply: usize, noisy_only: bool) {
        let Step { board, first, noisy, quiet, losing, .. } = &mut self.line[ply];
        (noisy.len, quiet.len, losing.len) = (0, 0, 0);
        let enemy = board.colors(!board.side_to_move());
        board.generate_moves(|mut set| {
            if noisy_only && set.piece != Piece::Pawn {
                set.to &= enemy;
            }
            for mv in set {
                if pack(mv) == *first {
                    continue;
                }
                if !is_quiet(board, mv) {
                    let gain = 32 * noisy_gain(board, mv) - piece_value(set.piece) / 8;
                    noisy.push(mv, NOISY + gain);
                } else if !noisy_only {
                    quiet.push(mv, 0);
                }
            }
            false
        });
    }

    fn score_quiets(&mut self, ply: usize) {
        for i in 0..self.line[ply].quiet.len {
            let here = &self.line[ply];
            let mv = here.quiet.moves[i];
            let packed = pack(mv);
            let score = if here.killers[0] == packed {
                KILLER + 1
            } else if here.killers[1] == packed {
                KILLER
            } else {
                self.quiet_history(ply, mv)
            };
            self.line[ply].quiet.scores[i] = score;
        }
    }

    //The next move to try, with its score: FIRST, above NOISY / 2 for captures and
    //promotions, KILLER or its history for quiet moves, and below LOSING / 2 for
    //captures that lose material, which are put off until last.
    fn next_move(&mut self, ply: usize, noisy_only: bool, skip_quiets: bool) -> Option<(Move, i32)> {
        let selective = self.engine.selective;
        loop {
            let here = &mut self.line[ply];
            match here.stage {
                Stage::First => {
                    here.stage = Stage::Generate;
                    match unpack(here.first).filter(|&mv| here.board.is_legal(mv)) {
                        Some(mv) if !noisy_only || !is_quiet(&here.board, mv) => {
                            return Some((mv, FIRST));
                        }
                        _ => here.first = 0,
                    }
                }
                Stage::Generate => {
                    here.stage = Stage::Noisy;
                    self.generate(ply, noisy_only);
                }
                Stage::Noisy => match here.noisy.take_best() {
                    Some((mv, score)) => {
                        self.expect(ply, mv);
                        let here = &mut self.line[ply];
                        if selective && !see_ge(&here.board, mv, 0) {
                            here.losing.push(mv, score - NOISY + LOSING);
                            continue;
                        }
                        return Some((mv, score));
                    }
                    None => here.stage = Stage::ScoreQuiets,
                },
                Stage::ScoreQuiets => {
                    here.stage = Stage::Quiet;
                    if !skip_quiets {
                        self.score_quiets(ply);
                    }
                }
                Stage::Quiet => match here.quiet.take_best() {
                    Some(next) if !skip_quiets => {
                        self.expect(ply, next.0);
                        return Some(next);
                    }
                    _ => here.stage = Stage::Losing,
                },
                Stage::Losing => return here.losing.take_best(),
            }
        }
    }

    fn quiescence(&mut self, ply: usize, mut alpha: i32, beta: i32) -> i32 {
        self.tick();
        if self.stopped {
            return 0;
        }
        let selective = self.engine.selective;
        let in_check = !self.line[ply].board.checkers().is_empty();
        //Being mated shows below, when no move is found. Stalemate is only looked for
        //where it is likely, as this takes time.
        if !in_check && (!selective || !has_pieces(&self.line[ply].board)) && !self.has_move(ply) {
            return 0;
        }
        if self.drawn(ply) {
            return if in_check && !self.has_move(ply) { ply as i32 - MATE } else { 0 };
        }
        if ply >= MAX_PLY {
            return self.evaluate(ply);
        }

        let key = self.line[ply].board.hash();
        let hit = if selective { self.engine.table.get(key) } else { None };
        if let (Some(e), true) = (hit, beta - alpha == 1) {
            let value = search_score(e.value as i32, ply);
            if e.bound().proves(value, alpha, beta) {
                return value;
            }
        }

        //In check there is no safe "do nothing" option, so search every evasion.
        if let Some(mv) = hit.and_then(|e| unpack(e.mv)) {
            self.expect(ply, mv);
        }
        let (mut best, mut raw) = (-INF, NONE);
        if !in_check {
            raw = match hit {
                Some(e) if e.eval as i32 != NONE => e.eval as i32,
                _ => self.evaluate(ply),
            };
            best = self.adjusted(ply, raw);
            if let Some(e) = hit {
                let value = search_score(e.value as i32, ply);
                if e.bound().proves(value, best, best + 1) {
                    best = value;
                }
            }
            if best >= beta {
                if hit.is_none() && selective {
                    self.engine.table.store(key, 0, table_score(best, ply), raw, 0, Bound::Lower);
                }
                return best;
            }
            alpha = alpha.max(best);
        }
        let floor = best;
        let mut best_move = 0;
        if in_check {
            self.line[ply].danger = attacked(&self.line[ply].board);
        }
        self.start_moves(ply, hit.map_or(0, |e| e.mv));
        while let Some((mv, score)) = self.next_move(ply, !in_check, false) {
            if selective && !in_check {
                let board = &self.line[ply].board;
                if score < 0 {
                    break;              //only losing captures are left
                }
                if floor + noisy_gain(board, mv) + 200 <= alpha && score != FIRST {
                    best = best.max(floor + noisy_gain(board, mv) + 200);
                    continue;
                }
                //So far behind that an even exchange doesn't help either
                if floor + 200 <= alpha && !see_ge(board, mv, 1) {
                    best = best.max(floor + 200);
                    continue;
                }
            }
            self.play(ply, mv);
            let score = -self.quiescence(ply + 1, -beta, -alpha);
            if self.stopped {
                return 0;
            }
            if score > best {
                best = score;
                if score > alpha {
                    alpha = score;
                    best_move = pack(mv);
                }
                if alpha >= beta {
                    break;
                }
            }
        }
        if best == -INF {
            return ply as i32 - MATE;
        }
        if selective {
            let bound = if best >= beta { Bound::Lower } else { Bound::Upper };
            self.engine.table.store(key, 0, table_score(best, ply), raw, best_move, bound);
        }
        best
    }

    //`cut` marks a position where a cutoff is expected.
    fn negamax(&mut self, ply: usize, mut depth: i32, mut alpha: i32, beta: i32, cut: bool) -> i32 {
        let reduced_by = std::mem::take(&mut self.line[ply].reduced);
        let key = self.line[ply].board.hash();
        let excluded = self.line[ply].excluded;
        if ply > 0 && excluded == 0 && self.repeats(key) {
            self.nodes += 1;
            return 0;
        }
        let selective = self.engine.selective;
        let in_check = !self.line[ply].board.checkers().is_empty();
        if depth <= 0 || ply >= MAX_PLY {
            return self.quiescence(ply, alpha, beta);
        }
        self.tick();
        if self.stopped {
            return 0;
        }
        if ply > 0 && self.drawn(ply) {
            return if in_check && !self.has_move(ply) { ply as i32 - MATE } else { 0 };
        }

        let pv = beta - alpha > 1;
        let hit = if excluded == 0 { self.engine.table.get(key) } else { None };
        let table_value = hit.map_or(NONE, |e| search_score(e.value as i32, ply));
        if let (Some(e), true) = (hit, selective && ply > 0 && !pv) {
            if e.depth as i32 >= depth && e.bound().proves(table_value, alpha, beta) {
                return table_value;
            }
        }
        let first = match (ply, self.best) {
            (0, Some((mv, _))) => pack(mv),
            _ => hit.map_or(0, |e| e.mv),
        };
        if let Some(mv) = unpack(first) {
            self.expect(ply, mv);
        }

        let (mut raw, mut eval) = (NONE, NONE);
        if !in_check && selective {
            if excluded != 0 {
                eval = self.line[ply].eval;
            } else {
                raw = match hit {
                    Some(e) if e.eval as i32 != NONE => e.eval as i32,
                    _ => self.evaluate(ply),
                };
                if hit.is_none() {
                    //only for the evaluation: this bound proves nothing
                    self.engine.table.store(key, 0, NO_BOUND, raw, 0, Bound::Upper);
                }
                eval = self.adjusted(ply, raw);
            }
        }
        self.line[ply].eval = eval;
        let improving = !in_check && ply >= 2
            && (self.line[ply - 2].eval == NONE || eval > self.line[ply - 2].eval);
        //The last move was hardly looked at, yet it cost the side that played it nothing.
        let before = if ply > 0 { self.line[ply - 1].eval } else { NONE };
        if reduced_by >= 3 && eval != NONE && before != NONE && eval <= -before {
            depth += 1;
        }
        self.line[ply].danger = attacked(&self.line[ply].board);
        self.line[ply + 1].killers = [0; 2];
        self.line[ply + 2].cutoffs = 0;

        if selective && !pv && !in_check && excluded == 0 && beta.abs() < MATE_THRESHOLD {
            //The table may know better than the static evaluation.
            let known = hit.is_some_and(|e| e.bound().proves(table_value, eval, eval + 1));
            let estimate = if known { table_value } else { eval };

            //So far ahead that a few quiet moves won't change it.
            if depth <= 8 && estimate < MATE_THRESHOLD
                && estimate - (30 + 46 * depth - 50 * improving as i32) >= beta
            {
                return (estimate + beta) / 2;
            }
            //So far behind that only captures could help.
            if depth <= 3 && estimate + 250 * depth <= alpha {
                let score = self.quiescence(ply, alpha, beta);
                if score <= alpha || self.stopped {
                    return score;
                }
            }
            //Still ahead after passing. In pawn endings a pass can be better than any
            //move, so it proves nothing there.
            if depth >= 3 && self.line[ply].mv.is_some() && estimate >= beta
                && eval >= beta && has_pieces(&self.line[ply].board)
            {
                let reduction = 3 + depth / 3 + ((estimate - beta) / 200).min(3);
                let next = self.line[ply].board.null_move().unwrap();
                self.engine.table.prefetch(next.hash());
                self.line[ply + 1].board = next;
                self.line[ply + 1].mv = None;
                self.line[ply + 1].moved = None;
                self.line[ply + 1].ready = false;
                self.path.push(key);
                let score = -self.negamax(ply + 1, depth - reduction, -beta, -beta + 1, !cut);
                self.path.pop();
                if self.stopped {
                    return 0;
                }
                if score >= beta {
                    return if score >= MATE_THRESHOLD { beta } else { score };
                }
            }
            //A capture that wins well more than needed in a shallower search will win
            //enough in a full one, unless the table already says otherwise.
            let target = beta + 180;
            let doubted = hit.is_some_and(|e| e.depth as i32 >= depth - 3 && table_value < target);
            if depth >= 5 && target < MATE_THRESHOLD && !doubted {
                self.start_moves(ply, first);
                self.path.push(key);
                while let Some((mv, order)) = self.next_move(ply, true, true) {
                    if order < 0 {
                        break;          //only losing captures are left
                    }
                    if !see_ge(&self.line[ply].board, mv, target - eval) {
                        continue;
                    }
                    self.play(ply, mv);
                    let mut score = -self.quiescence(ply + 1, -target, -target + 1);
                    if score >= target {
                        score = -self.negamax(ply + 1, depth - 4, -target, -target + 1, !cut);
                    }
                    if self.stopped || score >= target {
                        self.path.pop();
                        if self.stopped {
                            return 0;
                        }
                        let value = table_score(score, ply);
                        self.engine.table.store(key, depth - 3, value, raw, pack(mv), Bound::Lower);
                        return if score >= MATE_THRESHOLD { score } else { score - 180 };
                    }
                }
                self.path.pop();
            }
        }

        //Is the table's move the only good one? Then look at it more deeply.
        let mut extension = 0;
        if let Some(e) = hit {
            if selective && ply > 0 && depth >= 6 && e.mv != 0
                && e.depth as i32 >= depth - 3 && e.bound() != Bound::Upper
                && table_value.abs() < MATE_THRESHOLD
            {
                let target = table_value - 2 * depth;
                self.line[ply].excluded = e.mv;
                let score = self.negamax(ply, (depth - 1) / 2, target - 1, target, cut);
                self.line[ply].excluded = 0;
                if self.stopped {
                    return 0;
                }
                if score < target {
                    extension = if !pv && score < target - 20 { 2 } else { 1 };
                } else if target >= beta {
                    return target;      //even without it, another move is good enough
                } else if table_value >= beta {
                    extension = -2;
                }
            }
        }
        if ply > 72 {
            extension = extension.min(0);
        }

        self.start_moves(ply, first);
        let (alpha_orig, mut best, mut best_move) = (alpha, -INF, None);
        let prune = selective && ply > 0 && has_pieces(&self.line[ply].board);
        let (mut skip_quiets, mut tried) = (false, 0);
        self.path.push(key);
        while let Some((mv, order)) = self.next_move(ply, false, skip_quiets) {
            let packed = pack(mv);
            if packed == excluded && excluded != 0 {
                continue;
            }
            let quiet = is_quiet(&self.line[ply].board, mv);
            let history = match order {
                _ if !quiet => 0,
                KILLER.. => self.quiet_history(ply, mv),
                _ => order,
            };
            let mut reduction =
                self.engine.reductions[depth.min(63) as usize][(tried as usize).min(63)];
            if prune && best > -MATE_THRESHOLD {
                let reduced = (depth - reduction / 1024).max(0);
                if quiet {
                    if tried >= (5 + 3 * depth * depth / 2) / (2 - improving as i32) {
                        skip_quiets = true;
                        continue;
                    }
                    //So far behind that a quiet move hardly ever makes up for it.
                    if !in_check && reduced <= 7 && order < KILLER
                        && eval + 80 + 70 * reduced + history / 128 <= alpha
                    {
                        skip_quiets = true;
                        continue;
                    }
                    if reduced <= 8 && !see_ge(&self.line[ply].board, mv, -25 * reduced * reduced) {
                        continue;
                    }
                } else if depth <= 8 && order < 0
                    && !see_ge(&self.line[ply].board, mv, -100 * depth)
                {
                    continue;
                }
            }

            self.play(ply, mv);
            self.line[ply].tried.push(mv, 0);
            tried += 1;
            let deeper = depth - 1 + if packed == first { extension } else { 0 };
            let mut score = -INF;
            if tried > 1 {
                let mut shallow = deeper;
                if selective && depth >= 2 && (quiet || order < 0) {
                    reduction += if pv { 0 } else { 1024 } + if cut { 1024 } else { 0 };
                    reduction += if improving { 0 } else { 512 };
                    reduction -= if order >= KILLER { 1024 } else { 0 };
                    //Replies to the other moves keep refuting them, so probably this one too.
                    reduction += if self.line[ply + 1].cutoffs > 3 { 1024 } else { 0 };
                    reduction -= history / 12;
                    //Where the evaluation needs a large correction, little is certain.
                    reduction -= if raw != NONE { 20 * (eval - raw).abs() } else { 0 };
                    let checks = !self.line[ply + 1].board.checkers().is_empty();
                    reduction -= if checks { 1024 } else { 0 };
                    shallow = (deeper - reduction / 1024).clamp(1.min(deeper), deeper);
                }
                //Later moves only have to be shown to be worse, which a null window does
                //cheaply; one that isn't gets its full depth, then the full window.
                self.line[ply + 1].reduced = deeper - shallow;
                score = -self.negamax(ply + 1, shallow, -alpha - 1, -alpha, true);
                if score > alpha && shallow < deeper {
                    score = -self.negamax(ply + 1, deeper, -alpha - 1, -alpha, !cut);
                }
            }
            if tried == 1 || (score > alpha && pv) {
                score = -self.negamax(ply + 1, deeper, -beta, -alpha, !pv && !cut);
            }
            if self.stopped {
                break;
            }
            if score > best {
                best = score;
                if score > alpha {
                    alpha = score;
                    best_move = Some(mv);
                    if ply == 0 {
                        self.best = Some((mv, score));
                        self.fresh = true;
                    }
                }
                if alpha >= beta {
                    self.remember(ply, depth);
                    //The move that allowed this was thought the best one: it isn't.
                    if ply > 0 && excluded == 0 && self.line[ply - 1].tried.len == 1 {
                        self.credit(ply - 1, depth, -1);
                    }
                    self.line[ply].cutoffs += 1;
                    break;
                }
            }
        }
        self.path.pop();
        if self.stopped {
            return 0;
        }
        if tried == 0 {
            //No move is legal, or only the excluded one.
            return match (excluded, in_check) {
                (0, true) => ply as i32 - MATE,
                (0, false) => 0,
                _ => alpha,
            };
        }

        if excluded == 0 {
            let bound = match best {
                b if b >= beta => Bound::Lower,
                b if b > alpha_orig => Bound::Exact,
                _ => Bound::Upper,
            };
            if selective && !in_check
                && best_move.is_none_or(|mv| is_quiet(&self.line[ply].board, mv))
                && bound.proves(best, eval, eval + 1) && best.abs() < MATE_THRESHOLD
            {
                self.learn_correction(ply, depth, best - eval);
            }
            if bound == Bound::Upper && ply > 0 {
                self.credit(ply - 1, depth, 1);
            }
            let mv = best_move.map_or(0, pack);
            self.engine.table.store(key, depth, table_score(best, ply), raw, mv, bound);
        }
        best
    }

    //If the move just played from `ply` is quiet, try it earlier next time (`sign` 1, as no
    //reply to it is good enough), or later (-1).
    fn credit(&mut self, ply: usize, depth: i32, sign: i32) {
        let Some(mv) = self.line[ply + 1].mv else { return };
        let Step { board, moved, danger, .. } = &self.line[ply];
        if !is_quiet(board, mv) {
            return;
        }
        let bonus = (100 * depth - 60).clamp(0, 1000) * sign;
        let (side, piece) = (board.side_to_move() as usize, board.piece_on(mv.from).unwrap() as usize);
        let memory = &mut self.engine.memory;
        nudge(&mut memory.quiet[side][risk(*danger, mv)][mv.from as usize][mv.to as usize], bonus);
        if let Some((p, to)) = moved {
            nudge(&mut memory.follow[0][*p as usize][*to as usize][piece][mv.to as usize], bonus);
        }
    }

    //The last move tried caused a cutoff. If it is quiet, try it earlier next time,
    //and the quiet moves tried before it later.
    fn remember(&mut self, ply: usize, depth: i32) {
        let bonus = (170 * depth - 100).clamp(0, 1700);
        let before = [self.line[ply].moved, if ply >= 1 { self.line[ply - 1].moved } else { None }];
        let Step { board, tried, killers, danger, .. } = &mut self.line[ply];
        let memory = &mut self.engine.memory;
        let best = *tried.list().last().unwrap();
        if !is_quiet(board, best) {
            return;
        }
        if killers[0] != pack(best) {
            *killers = [pack(best), killers[0]];
        }
        let side = board.side_to_move() as usize;
        for &mv in tried.list().iter().filter(|&&mv| is_quiet(board, mv)) {
            let bonus = if mv == best { bonus } else { -bonus };
            let piece = board.piece_on(mv.from).unwrap() as usize;
            let (from, to) = (mv.from as usize, mv.to as usize);
            nudge(&mut memory.quiet[side][risk(*danger, mv)][from][to], bonus);
            if ply < EARLY {
                nudge(&mut memory.early[ply][from][to], bonus);
            }
            for (follow, moved) in memory.follow.iter_mut().zip(before) {
                if let Some((p, to)) = moved {
                    nudge(&mut follow[p as usize][to as usize][piece][mv.to as usize], bonus);
                }
            }
        }
    }

    //The root move, then the table's best moves.
    fn principal_variation(&self, mut mv: Move, length: u32) -> Vec<String> {
        let mut board = self.line[0].board.clone();
        let (mut names, mut seen) = (Vec::new(), Vec::new());
        loop {
            names.push(uci::to_uci(&board, mv));
            seen.push(board.hash());
            board.play_unchecked(mv);
            let next = match self.engine.table.get(board.hash()) {
                Some(e) if e.bound() != Bound::Upper => e.mv,
                _ => return names,
            };
            if names.len() >= length as usize || seen.contains(&board.hash()) {
                return names;
            }
            match uci::legal_moves(&board).into_iter().find(|&m| pack(m) == next) {
                Some(m) => mv = m,
                None => return names,
            }
        }
    }
}

impl<E: Evaluator> Search<'_, E> {
    //One depth, first with a narrow window around the last score.
    fn search_root(&mut self, depth: i32, last: i32) {
        let mut width = 15;
        let (mut alpha, mut beta) = (-INF, INF);
        if self.engine.selective && depth >= 4 && last.abs() < MATE_THRESHOLD {
            (alpha, beta) = (last - width, last + width);
        }
        self.fresh = false;
        loop {
            let score = self.negamax(0, depth, alpha, beta, false);
            if self.stopped {
                return;
            }
            width *= 2;
            if score <= alpha && alpha > -INF {
                beta = (alpha + beta) / 2;
                alpha = if width > 500 { -INF } else { (score - width).max(-INF) };
            } else if score >= beta && beta < INF {
                beta = if width > 500 { INF } else { (score + width).min(INF) };
            } else {
                return;
            }
        }
    }
}

impl Engine {
    //Full-window value of one position, for the tests.
    pub fn value<E: Evaluator>(
        &mut self, eval: &E, board: &Board, game: &[u64], depth: u32,
    ) -> (i32, u64) {
        let mut search = Search::new(eval, self, board, game);
        let score = search.negamax(0, depth as i32, -INF, INF, false);
        (outer_score(score), search.nodes)
    }

    //Iterative deepening within the budget. `game` is the hashes of the positions
    //preceding `board`; `report` hears of each completed depth, and of a better
    //move found in the one that was cut short.
    pub fn best_move<E: Evaluator>(
        &mut self, eval: &E, board: &Board, game: &[u64], max_depth: u32, movetime_s: f64,
        mut report: Option<&mut dyn FnMut(Iteration)>,
    ) -> SearchResult {
        //An infinite (or unrepresentably long) budget means no deadline.
        let deadline = Duration::try_from_secs_f64(movetime_s.max(0.0))
            .ok()
            .and_then(|d| Instant::now().checked_add(d));
        let mut result = SearchResult { best_uci: "0000".to_string(), score: 0, nodes: 0, depth: 0 };
        let Some(&fallback) = uci::legal_moves(board).first() else {
            return result;
        };
        self.table.next_turn();
        self.memory.early = [[[0; 64]; 64]; EARLY];
        let mut search = Search::new(eval, self, board, game);
        search.deadline = deadline;
        let mut best = fallback;

        for depth in 1..=max_depth.min(MAX_PLY as u32 - 1) {
            search.search_root(depth as i32, result.score);
            //A depth cut short still counts if it has a move: the previous best is
            //searched first, so any other move beat it.
            let Some((mv, score)) = search.best.filter(|_| search.fresh) else { break };
            let changed = mv != best;
            best = mv;
            if !search.stopped {
                result.score = outer_score(score);
                result.depth = depth;
            }
            if !search.stopped || changed {
                if let Some(report) = report.as_mut() {
                    let pv = search.principal_variation(mv, depth);
                    let (score, nodes) = (outer_score(score), search.nodes);
                    report(Iteration { depth, score, nodes, pv });
                }
            }
            let late = search.deadline.is_some_and(|d| Instant::now() >= d);
            //Mate within the depth searched can't be improved on. One further away may
            //only be remembered: stopping there, turn after turn, gets no closer to it.
            if search.stopped || late || MATE - score.abs() <= depth as i32 {
                break;
            }
        }
        result.best_uci = uci::to_uci(board, best);
        result.nodes = search.nodes;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    //The hash worked out ahead is that of the position after nearly every move.
    #[test]
    fn hash_after_a_move() {
        let (keys, mut right, mut all) = (Keys::new(), 0, 0);
        for start in 0..20 {
            let mut board = Board::default();
            for turn in 0..120 {
                let moves = uci::legal_moves(&board);
                if moves.is_empty() {
                    break;
                }
                for &mv in &moves {
                    let mut after = board.clone();
                    after.play_unchecked(mv);
                    let rights = Color::ALL.iter().all(|&c| after.castle_rights(c) == board.castle_rights(c));
                    let same = keys.after(&board, mv) == after.hash();
                    assert!(same || !rights || after.en_passant().is_some() || board.en_passant().is_some());
                    (right, all) = (right + same as u32, all + 1);
                }
                board.play_unchecked(moves[(turn * 7919 + start * 131 + 13) % moves.len()]);
            }
        }
        assert!(right * 100 > all * 90, "{right} of {all}");
    }
}
