//Scores positions with Stockfish. It replaces Stockfish's own main.cpp.
//  label <depth> <folder>      sets the values in a folder of training positions, and
//                              shuffles each part: in the order they were found,
//                              scoring is faster
//  label <depth> raw <file>    prints the scores of a file's positions, as 16-bit numbers
//Depth 0 is its evaluation, without a search. Otherwise positions whose best move is a
//capture or promotion are left out: DeepSalmon searches those moves before it trusts an
//evaluation, so its network shouldn't learn to guess at them.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <variant>
#include <vector>

#include "bitboard.h"
#include "engine.h"
#include "evaluate.h"
#include "misc.h"
#include "nnue/network.h"
#include "nnue/nnue_accumulator.h"
#include "position.h"
#include "score.h"
#include "search.h"
#include "uci.h"

using namespace Stockfish;
namespace NN = Eval::NNUE;

//As in data.rs
struct Record {
    uint64_t men;
    uint8_t  kinds[16];
    int16_t  value;
    int8_t   result;
    uint8_t  unused[5];
};
static_assert(sizeof(Record) == 32);

//The record has the side to move as White.
std::string fen_of(const Record& r) {
    char board[64] = {};
    int  i         = 0;
    for (uint64_t men = r.men; men; men &= men - 1, ++i)
        board[__builtin_ctzll(men)] = "PNBRQKpnbrqk"[r.kinds[i / 2] >> 4 * (i % 2) & 15];
    std::string fen;
    fen.reserve(90);
    for (int rank = 7; rank >= 0; --rank)
    {
        int empty = 0;
        for (int file = 0; file < 8; ++file)
        {
            char c = board[8 * rank + file];
            if (!c)
            {
                ++empty;
                continue;
            }
            if (empty)
                fen += char('0' + empty);
            empty = 0;
            fen += c;
        }
        if (empty)
            fen += char('0' + empty);
        if (rank)
            fen += '/';
    }
    return fen + " w - - 0 1";
}

//Scores are for the side to move, in Stockfish's internal units.
struct Scorer {
    const NN::Networks&                    networks;
    NN::AccumulatorStack                   stack;
    std::unique_ptr<NN::AccumulatorCaches> caches;
    std::unique_ptr<Engine>                engine;
    Search::LimitsType                     limits;
    Score                                  found;
    std::string                            best;        //the best move, after a search

    Scorer(const NN::Networks& n, int depth) :
        networks(n), caches(std::make_unique<NN::AccumulatorCaches>(n)) {
        if (!depth)
            return;
        engine = std::make_unique<Engine>();
        engine->set_on_update_no_moves([this](const auto& info) { found = info.score; });
        engine->set_on_update_full([this](const auto& info) {
            found = info.score;
            best  = info.pv.substr(0, info.pv.find(' '));
        });
        engine->set_on_iter([](const auto&) {});
        engine->set_on_bestmove([](auto, auto) {});
        engine->set_on_verify_networks([](auto) {});
        limits.depth = depth;
    }

    int score(const Record& r) {
        std::string fen = fen_of(r);
        Position    position;
        StateInfo   state;
        position.set(fen, false, &state);
        if (!engine)
        {
            stack.reset(position, networks, *caches);
            return Eval::evaluate(networks, position, stack, *caches, 0);
        }
        engine->set_position(fen, {});
        engine->go(limits);
        engine->wait_for_search_finished();
        if (!found.is<Score::InternalUnits>())
            return found.is<Score::Mate>() && found.get<Score::Mate>().plies <= 0 ? -10000 : 10000;
        //It comes in centipawns, whose size depends on the men left.
        constexpr int big = 1000000;
        return int(std::lround(double(found.get<Score::InternalUnits>().value) * big
                               / UCIEngine::to_cp(big, position)));
    }
};

//Is a move such as e2e4 no capture or promotion? The FENs allow no en passant.
bool is_quiet(const Record& r, const std::string& move) {
    return move.size() == 4 && !(r.men >> (move[2] - 'a' + 8 * (move[3] - '1')) & 1);
}

//The expected result, -32000 to 32000, as data.rs's value_of reckons it.
int16_t value_of(int score) {
    auto win = [](double s) { return 1 / (1 + std::exp((270 - s) / 340)); };
    return int16_t(std::lround((win(score) - win(-score)) * 32000));
}

std::vector<Record> read(const std::string& path) {
    std::vector<Record> records(std::filesystem::file_size(path) / sizeof(Record));
    FILE*               f = std::fopen(path.c_str(), "rb");
    if (!f || std::fread(records.data(), sizeof(Record), records.size(), f) != records.size())
        std::exit((std::perror(path.c_str()), 1));
    std::fclose(f);
    return records;
}

int main(int argc, char* argv[]) {
    Bitboards::init();
    Position::init();
    auto networks = std::make_unique<NN::Networks>(
      NN::NetworkBig({EvalFileDefaultNameBig, "None", ""}, NN::EmbeddedNNUEType::BIG),
      NN::NetworkSmall({EvalFileDefaultNameSmall, "None", ""}, NN::EmbeddedNNUEType::SMALL));
    networks->big.load("", "");
    networks->small.load("", "");

    const int depth = argc > 1 ? std::atoi(argv[1]) : 0;
    if (argc == 4 && std::string(argv[2]) == "raw")
    {
        Scorer scorer(*networks, depth);
        for (const Record& r : read(argv[3]))
        {
            int16_t score = int16_t(scorer.score(r));
            std::fwrite(&score, 2, 1, stdout);
        }
        return 0;
    }
    if (argc != 3)
        return std::fprintf(stderr, "usage: label <depth> [raw] <path>\n"), 2;

    std::vector<std::string> paths;
    for (const auto& entry : std::filesystem::directory_iterator(argv[2]))
        if (entry.path().extension() == ".bin")
            paths.push_back(entry.path());
    std::atomic<size_t>      next = 0, total = 0;
    std::vector<std::thread> threads;
    for (unsigned i = 0; i < std::thread::hardware_concurrency(); ++i)
        threads.emplace_back([&] {
            Scorer scorer(*networks, depth);
            for (size_t n; (n = next++) < paths.size();)
            {
                auto records = read(paths[n]);
                size_t kept = 0;
                for (Record r : records)
                {
                    r.value = value_of(scorer.score(r));
                    if (!depth || is_quiet(r, scorer.best))
                        records[kept++] = r;
                }
                records.resize(kept);
                std::shuffle(records.begin(), records.end(), std::mt19937_64(n));
                std::string copy = paths[n] + ".tmp";
                FILE*       f    = std::fopen(copy.c_str(), "wb");
                if (!f || std::fwrite(records.data(), sizeof(Record), records.size(), f) != records.size()
                    || std::fclose(f))
                    std::exit((std::perror(copy.c_str()), 1));
                std::filesystem::rename(copy, paths[n]);
                total += records.size();
            }
        });
    for (auto& t : threads)
        t.join();
    std::printf("%zu positions\n", total.load());
}
