#!/bin/bash
set -e

DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=== Compiling original sparse_rnn.c ==="
cc -O2 -dynamiclib -o "$DIR/sparse_rnn.dylib" "$DIR/sparse_rnn.c"

echo "=== Compiling optimized sparse_rnn_fast.c ==="
cc -O3 -march=native -ffast-math -dynamiclib -o "$DIR/sparse_rnn_fast.dylib" "$DIR/sparse_rnn_fast.c"

echo "=== Compiling int8 sparse_rnn_int8.c ==="
cc -O3 -march=native -ffast-math -dynamiclib -o "$DIR/sparse_rnn_int8.dylib" "$DIR/sparse_rnn_int8.c"

echo "=== All compiled ==="
ls -la "$DIR"/*.dylib
