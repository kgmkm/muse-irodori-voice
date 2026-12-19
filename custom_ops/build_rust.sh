#!/bin/sh
# Build libirodori_snake_op_rust.so — the Rust port of the SnakeFused custom op.
#
# Requires: a Rust toolchain via rustup (~/.cargo). The crate lives in
# rust/ (cdylib, no external dependencies). Baseline ISA is x86-64-v3 via
# rust/.cargo/config.toml; AVX-512 is used only through runtime CPU
# detection with a scalar fallback, same as the C build (build.sh).
#
# Output: custom_ops/libirodori_snake_op_rust.so. Switching the library a
# session actually loads is a separate, deliberate step — see README.md.
set -e
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release --manifest-path rust/Cargo.toml
cp rust/target/release/libirodori_snake_op.so libirodori_snake_op_rust.so
echo "built: $PWD/libirodori_snake_op_rust.so"
