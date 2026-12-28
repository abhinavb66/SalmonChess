"""Flask server for the SalmonChess local web UI."""

import itertools
import json
import os
import sys
import threading
import time

import chess
import cozy_chess as cc
from flask import Flask, jsonify, render_template, request

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import eval as salmon_eval  # noqa: E402

from uci_client import UCIClient  # noqa: E402


app = Flask(__name__)
_lock = threading.Lock()

ENGINES_JSON = os.path.join(os.path.dirname(__file__), "engines.json")
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _load_engines():
    with open(ENGINES_JSON) as f:
        return json.load(f)


def _cmd_for_engine(engine_id):
    """Return the subprocess cmd list for the given engine id."""
    engines = _load_engines()
    for e in engines:
        if e["id"] == engine_id:
            if e.get("type") == "builtin":
                script = e.get("script", "Salmon.py")
                return [sys.executable, "-u", os.path.join(REPO_ROOT, script)]
            elif e.get("type") == "external":
                path = e.get("path", "")
                if not path:
                    raise ValueError(f"engine '{engine_id}' has no path configured")
                return [path]
            else:
                raise ValueError(f"unknown engine type: {e.get('type')}")
    raise ValueError(f"engine '{engine_id}' not found in engines.json")


def _new_state():
    return {
        "board": chess.Board(),
        "mode": "human_vs_engine",   # human_vs_engine | human_vs_human | engine_vs_engine
        "human_color": chess.WHITE,
        "history": [],               # UCI move strings
        "plies": [],                 #per-move records, parallel to history
        "has_game": False,           #true after the first /api/new_game
        "resigned": None,            #None | "w" | "b" | "stopped"
        "start_fen": chess.STARTING_FEN,
        "engine_white": None,        # UCIClient or None
        "engine_black": None,        # UCIClient or None
        "engine_white_id": "salmon", # engine id playing White (when engine-driven)
        "engine_black_id": "salmon", # engine id playing Black
        "movetime_ms": 1000,
    }


state = _new_state()

#same limits as the settings dialog (static/js/settings.js)
MOVETIME_MIN_MS, MOVETIME_MAX_MS = 100, 5000


def _movetime_ms(value):
    """Whole milliseconds within the limits, or None if value isn't a finite number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if value != value or value in (float("inf"), float("-inf")):
        return None
    #out of range is clamped rather than rejected, as the dialog does
    return int(min(MOVETIME_MAX_MS, max(MOVETIME_MIN_MS, value)))


#What the engine to move is thinking, or thought last. It has its own lock
#because it is read while /api/engine_move holds _lock.
_thinking_lock = threading.Lock()
_thinking = None
_search_ids = itertools.count(1)


def _start_thinking(board):
    global _thinking
    white = board.turn == chess.WHITE
    with _thinking_lock:
        _thinking = {
            "id": next(_search_ids), "fen": board.fen(), "ply": len(state["history"]),
            "move_number": board.fullmove_number, "color": "w" if white else "b",
            "engine_id": state["engine_white_id" if white else "engine_black_id"],
            "active": True, "move": None, "info": {}, "trail": [],
        }
        return _thinking


def _hear(search, update):
    with _thinking_lock:
        if not search["active"]:
            return
        info = search["info"]
        info.update(update)
        #an alpha-beta names one best move a depth: keep its changes of mind
        if "depth" in update and update.get("pv"):
            trail, move = search["trail"], update["pv"][0]
            if not trail or trail[-1]["uci"] != move:
                trail.append({"uci": move})
            trail[-1].update(depth=update["depth"], score=update.get("score"))


def _clear_thinking():
    global _thinking
    with _thinking_lock:
        _thinking = None


#Standard notation for a line from board, up to its first illegal move
def _san_line(board, line):
    board, out = board.copy(stack=False), []
    for uci in line:
        try:
            move = board.parse_uci(uci)
        except ValueError:
            break
        out.append(board.san(move))
        board.push(move)
    return out


def _thinking_payload():
    with _thinking_lock:
        if _thinking is None:
            return None
        search = {**_thinking, "info": dict(_thinking["info"]),
                  "trail": [dict(t) for t in _thinking["trail"]]}
    board = chess.Board(search.pop("fen"))
    info, trail = search.pop("info"), search.pop("trail")
    san = lambda uci: (_san_line(board, [uci]) or [None])[0]
    shares = info.get("shares")
    if shares:
        kind = "tree" if shares[0][2] else "policy"
        candidates = [{"san": san(m), "share": p, "score": s} for m, p, s in shares]
    else:
        kind = "depth" if "depth" in info else None
        candidates = [{"san": san(t["uci"]), "depth": t["depth"], "score": t["score"]}
                      for t in reversed(trail)]
    search.update(
        kind=kind, candidates=[c for c in candidates if c["san"]],
        pv=_san_line(board, info.get("pv", [])), only_move=board.legal_moves.count() == 1,
        move=search["move"] and san(search["move"]),
        **{k: info.get(k) for k in ("depth", "score", "nodes", "nps", "time_ms")})
    return search


PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def _eval_fen(fen):
    try:
        #The UI keeps a python-chess board; eval works on cozy-chess boards.
        return int(salmon_eval.eval_board(cc.Board.from_fen(fen)))
    except Exception:
        return 0


def _material(board):
    return sum(v * (len(board.pieces(pt, chess.WHITE)) - len(board.pieces(pt, chess.BLACK)))
               for pt, v in PIECE_VALUES.items())


def _push(move, think_ms):
    """The only place a move is pushed: keeps history and plies in lockstep."""
    board = state["board"]
    san = board.san(move)
    color = "w" if board.turn == chess.WHITE else "b"
    if board.is_en_passant(move):
        captured = "p"
    else:
        piece = board.piece_at(move.to_square)
        captured = piece.symbol().lower() if piece else None
    board.push(move)
    state["history"].append(move.uci())
    state["plies"].append({
        "uci": move.uci(), "san": san, "fen_after": board.fen(),
        "eval_cp_after": _eval_fen(board.fen()), "think_ms": think_ms,
        "captured": captured, "color": color,
    })


def _shutdown_engines():
    for key in ("engine_white", "engine_black"):
        client = state.get(key)
        if client is not None:
            try:
                client.quit()
            except Exception:
                pass
            state[key] = None


def _spawn_engines(mode, human_color, white_id, black_id):
    """Spawn whichever engine subprocesses the mode needs (white, black); on failure
    the ones already started are quit and the error propagates."""
    want_w = mode == "engine_vs_engine" or (mode == "human_vs_engine" and human_color == chess.BLACK)
    want_b = mode == "engine_vs_engine" or (mode == "human_vs_engine" and human_color == chess.WHITE)
    made = []
    try:
        for want, eid in ((want_w, white_id), (want_b, black_id)):
            made.append(UCIClient(cmd=_cmd_for_engine(eid)) if want else None)
    except Exception:
        for c in made:
            if c is not None:
                try:
                    c.quit()
                except Exception:
                    pass
        raise
    return made


def _engine_for_turn():
    board = state["board"]
    if board.turn == chess.WHITE:
        return state["engine_white"]
    return state["engine_black"]


def _is_human_turn():
    mode = state["mode"]
    board = state["board"]
    if mode == "human_vs_human":
        return True
    if mode == "engine_vs_engine":
        return False
    return board.turn == state["human_color"]


_TERMINATIONS = {
    chess.Termination.CHECKMATE: "checkmate",
    chess.Termination.STALEMATE: "stalemate",
    chess.Termination.INSUFFICIENT_MATERIAL: "insufficient material",
    chess.Termination.SEVENTYFIVE_MOVES: "fifty-move rule",
    chess.Termination.FIVEFOLD_REPETITION: "threefold repetition",
}


def _result():
    """(result, reason) or (None, None). Draws are claimed on the current position
    (not claim_draw=True, which also fires when a claim is merely available next move)."""
    board = state["board"]
    resigned = state["resigned"]
    if resigned == "stopped":
        return "*", "stopped"
    if resigned:
        return ("0-1" if resigned == "w" else "1-0"), "resignation"
    outcome = board.outcome()
    if outcome:
        return outcome.result(), _TERMINATIONS[outcome.termination]
    if board.is_repetition(3):
        return "1/2-1/2", "threefold repetition"
    if board.is_fifty_moves():
        return "1/2-1/2", "fifty-move rule"
    return None, None


def _game_over():
    return _result()[0] is not None


def _swings(plies, start_eval_cp):
    """Top 3 plies by absolute eval change; sorted() is stable so ties keep game order."""
    out = []
    before = start_eval_cp
    for i, p in enumerate(plies):
        after = p["eval_cp_after"]
        out.append({"ply": i, "san": p["san"], "before_cp": before, "after_cp": after})
        before = after
    return sorted(out, key=lambda x: -abs(x["after_cp"] - x["before_cp"]))[:3]


def _state_payload():
    board = state["board"]
    last_move = state["history"][-1] if state["history"] else None
    start = chess.Board(state["start_fen"])
    result, reason = _result()
    start_eval = _eval_fen(state["start_fen"])
    return {
        "fen": board.fen(),
        "turn": "w" if board.turn == chess.WHITE else "b",
        "mode": state["mode"],
        "human_color": "w" if state["human_color"] == chess.WHITE else "b",
        "engine_white_id": state["engine_white_id"],
        "engine_black_id": state["engine_black_id"],
        "is_check": board.is_check(),
        "is_game_over": result is not None,
        "result": result,
        "result_reason": reason,
        "last_move": last_move,
        "history": list(state["history"]),
        "eval_cp": _eval_fen(board.fen()),
        "has_game": state["has_game"],
        "start_fen": state["start_fen"],
        "start_eval_cp": start_eval,
        "start_fullmove": start.fullmove_number,
        "start_turn": "w" if start.turn == chess.WHITE else "b",
        "plies": list(state["plies"]),
        "swings": _swings(state["plies"], start_eval),
        "material": _material(board),
        "is_human_turn": _is_human_turn(),
        "legal_moves": [m.uci() for m in board.legal_moves],
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/engines", methods=["GET"])
def api_engines():
    """Return the list of available engines from engines.json."""
    try:
        engines = _load_engines()
        return jsonify([{k: e[k] for k in ("id", "label", "elo", "blurb", "tags", "icon") if k in e}
                         for e in engines])
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/state", methods=["GET"])
def api_state():
    with _lock:
        return jsonify(_state_payload())


@app.route("/api/thinking", methods=["GET"])
def api_thinking():
    return jsonify(_thinking_payload())


@app.route("/api/new_game", methods=["POST"])
def api_new_game():
    data = request.get_json(silent=True) or {}
    mode = data.get("mode", "human_vs_engine")
    human_color_str = data.get("human_color", "w")
    #Per-side engine ids; a legacy single engine_id applies to both sides.
    legacy_id = data.get("engine_id")
    engine_white_id = data.get("engine_white_id",
                               legacy_id or state["engine_white_id"])
    engine_black_id = data.get("engine_black_id",
                               legacy_id or state["engine_black_id"])
    fen = data.get("fen")
    movetime_ms = _movetime_ms(data.get("movetime_ms", 1000))
    if movetime_ms is None:
        return jsonify({"error": "movetime_ms must be a number of milliseconds"}), 400

    if mode not in ("human_vs_engine", "human_vs_human", "engine_vs_engine"):
        return jsonify({"error": f"unknown mode: {mode}"}), 400

    with _lock:
        try:
            board = chess.Board(fen) if fen else chess.Board()
        except ValueError as e:
            return jsonify({"error": f"invalid FEN: {e}"}), 400
        if not board.is_valid():
            return jsonify({"error": f"invalid FEN: {board.status().name}"}), 400
        human_color = chess.WHITE if human_color_str == "w" else chess.BLACK
        #Spawn first: a failure leaves the previous game untouched.
        try:
            white, black = _spawn_engines(mode, human_color, engine_white_id, engine_black_id)
        except Exception as e:
            return jsonify({"error": f"failed to start engine: {e}"}), 500
        _shutdown_engines()
        _clear_thinking()
        state["engine_white"], state["engine_black"] = white, black
        state["board"] = board
        state["mode"] = mode
        state["human_color"] = human_color
        state["engine_white_id"] = engine_white_id
        state["engine_black_id"] = engine_black_id
        state["history"] = []
        state["plies"] = []
        state["resigned"] = None
        state["has_game"] = True
        state["start_fen"] = board.fen()
        state["movetime_ms"] = movetime_ms
        return jsonify(_state_payload())


@app.route("/api/move", methods=["POST"])
def api_move():
    data = request.get_json(silent=True) or {}
    uci = data.get("uci")
    if not uci:
        return jsonify({"error": "missing 'uci'"}), 400

    with _lock:
        board = state["board"]
        if _game_over():
            return jsonify({"error": "game is over"}), 400
        if state["mode"] == "engine_vs_engine":
            return jsonify({"error": "human moves not allowed in engine_vs_engine mode"}), 400
        if state["mode"] == "human_vs_engine" and board.turn != state["human_color"]:
            return jsonify({"error": "not your turn"}), 400

        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            return jsonify({"error": f"invalid UCI: {uci}"}), 400

        # Auto-promote to queen if UI sent a pawn-to-last-rank move without promotion
        if move.promotion is None:
            piece = board.piece_at(move.from_square)
            if piece and piece.piece_type == chess.PAWN:
                to_rank = chess.square_rank(move.to_square)
                if to_rank == 0 or to_rank == 7:
                    move = chess.Move(move.from_square, move.to_square, promotion=chess.QUEEN)

        if move not in board.legal_moves:
            return jsonify({"error": f"illegal move: {uci}"}), 400

        _push(move, None)
        return jsonify(_state_payload())


@app.route("/api/engine_move", methods=["POST"])
def api_engine_move():
    with _lock:
        board = state["board"]
        if _game_over():
            return jsonify({"error": "game is over"}), 400
        engine = _engine_for_turn()
        if engine is None:
            return jsonify({"error": "no engine configured for this side"}), 400
        search = _start_thinking(board)
        try:
            t0 = time.perf_counter()
            uci = engine.bestmove(board, movetime_ms=state["movetime_ms"],
                                  on_info=lambda info: _hear(search, info))
            think_ms = int((time.perf_counter() - t0) * 1000)
        except Exception as e:
            _clear_thinking()
            return jsonify({"error": f"engine error: {e}"}), 500
        if not uci or uci == "0000":
            _clear_thinking()
            return jsonify({"error": "engine returned no move"}), 500
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            _clear_thinking()
            return jsonify({"error": f"engine returned invalid UCI: {uci}"}), 500
        if move not in board.legal_moves:
            _clear_thinking()
            return jsonify({"error": f"engine returned illegal move: {uci}"}), 500
        with _thinking_lock:
            search.update(active=False, move=uci)
        _push(move, think_ms)
        return jsonify(_state_payload())


@app.route("/api/undo", methods=["POST"])
def api_undo():
    with _lock:
        board = state["board"]
        state["resigned"] = None
        if not state["history"]:
            return jsonify(_state_payload())
        _clear_thinking()
        pops = 2 if state["mode"] == "human_vs_engine" and len(state["history"]) >= 2 else 1
        for _ in range(pops):
            if state["history"]:
                board.pop()
                state["history"].pop()
                state["plies"].pop()
        return jsonify(_state_payload())


@app.route("/api/resign", methods=["POST"])
def api_resign():
    with _lock:
        if not _game_over():
            if state["mode"] == "engine_vs_engine":
                state["resigned"] = "stopped"
            elif state["mode"] == "human_vs_engine":
                state["resigned"] = "w" if state["human_color"] == chess.WHITE else "b"
            else:
                state["resigned"] = "w" if state["board"].turn == chess.WHITE else "b"
        return jsonify(_state_payload())


@app.route("/api/legal", methods=["GET"])
def api_legal():
    square_str = request.args.get("square", "")
    try:
        square = chess.parse_square(square_str)
    except ValueError:
        return jsonify({"error": f"bad square: {square_str}"}), 400
    with _lock:
        board = state["board"]
        targets = sorted({
            chess.square_name(m.to_square)
            for m in board.legal_moves
            if m.from_square == square
        })
        return jsonify({"from": square_str, "targets": targets})


if __name__ == "__main__":
    try:
        app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
    finally:
        _shutdown_engines()
