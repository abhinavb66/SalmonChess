#!/usr/bin/env bash
#Builds label/label: Stockfish 17.1's evaluation (GPL-3.0) around main.cpp, from the
#source that Debian keeps, networks included. Needs curl, make and g++.
set -e
cd "$(dirname "$0")"
mkdir -p build
if [ ! -d build/src ]; then
    curl -L --fail -o build/stockfish.tar.gz \
        http://deb.debian.org/debian/pool/main/s/stockfish/stockfish_17.orig.tar.gz
    echo "d4472666e7121c5f167eac4358b9e3fd41f2694c451ee552eb2e18cdf3583da2  build/stockfish.tar.gz" | sha256sum -c
    tar xzf build/stockfish.tar.gz -C build --strip-components 1
fi
cp main.cpp build/src/
make -C build/src -j"$(nproc)" build ARCH="${1:-native}" COMP=gcc EXE=label
mv build/src/label label
