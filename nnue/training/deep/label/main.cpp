//Scores positions with Stockfish's evaluation (its networks, no search). It replaces
//Stockfish's own main.cpp.
//  label <folder>        sets the values in a folder of training positions, and shuffles
//                        each part: in the order they were found, scoring is faster
//  label raw <file>      prints the scores of a file's positions, as 16-bit numbers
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
#include <vector>

#include "bitboard.h"
#include "evaluate.h"
#include "misc.h"
#include "nnue/network.h"
#include "nnue/nnue_accumulator.h"
#include "position.h"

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

struct Scorer {
    const NN::Networks&                    networks;
    NN::AccumulatorStack                   stack;
    std::unique_ptr<NN::AccumulatorCaches> caches;

    explicit Scorer(const NN::Networks& n) :
        networks(n), caches(std::make_unique<NN::AccumulatorCaches>(n)) {}

    //For the side to move, in Stockfish's internal units. The record has it as White.
    int score(const Record& r) {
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
        fen += " w - - 0 1";
        Position  position;
        StateInfo state;
        position.set(fen, false, &state);
        stack.reset(position, networks, *caches);
        return Eval::evaluate(networks, position, stack, *caches, 0);
    }
};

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

    if (argc == 3 && std::string(argv[1]) == "raw")
    {
        Scorer scorer(*networks);
        for (const Record& r : read(argv[2]))
        {
            int16_t score = int16_t(scorer.score(r));
            std::fwrite(&score, 2, 1, stdout);
        }
        return 0;
    }
    if (argc != 2)
        return std::fprintf(stderr, "usage: label [raw] <path>\n"), 2;

    std::vector<std::string> paths;
    for (const auto& entry : std::filesystem::directory_iterator(argv[1]))
        if (entry.path().extension() == ".bin")
            paths.push_back(entry.path());
    std::atomic<size_t>      next = 0, total = 0;
    std::vector<std::thread> threads;
    for (unsigned i = 0; i < std::thread::hardware_concurrency(); ++i)
        threads.emplace_back([&] {
            Scorer scorer(*networks);
            for (size_t n; (n = next++) < paths.size();)
            {
                auto records = read(paths[n]);
                for (Record& r : records)
                    r.value = value_of(scorer.score(r));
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
