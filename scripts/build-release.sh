#!/bin/sh
# Builds the fornace-receipt binary of a commit, so that a second build of the
# same commit gives the same bytes. The engine hash of a receipt is the hash
# of this binary.
#
# Usage: scripts/build-release.sh [commit]     (the default is HEAD)
# Output: target/release-build/fornace-receipt, and its SHA-256.
#
# The bytes can also change with the Xcode version. The script prints it.
set -eu

# The Rust version of the build. Another version can give other bytes.
RUST="rustc 1.98.1 (48a229cea 2026-09-01)"

fail() { echo "build-release: $*" >&2; exit 1; }

[ "$(uname -s)" = Darwin ] || fail "this build needs macOS"
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$root"
commit=$(git rev-parse --verify --quiet "${1:-HEAD}^{commit}") || fail "no commit ${1:-HEAD}"
[ "$(rustc --version)" = "$RUST" ] ||
    fail "needs $RUST, found $(rustc --version). Set RUSTUP_TOOLCHAIN=1.98.1"

# The source is the commit, not the working tree. The directory is empty, so
# no object of an older SDK stays in the build.
out=$root/target/release-build
rm -rf "$out"
mkdir -p "$out/src"
git archive "$commit" | tar -x -C "$out/src"
cd "$out/src"

# The real paths, because the compiler does not follow a link in a prefix.
src=$(pwd -P)
mkdir -p "${CARGO_HOME:-$HOME/.cargo}"
cargo_home=$(cd "${CARGO_HOME:-$HOME/.cargo}" && pwd -P)
sysroot=$(cd "$(rustc --print sysroot)" && pwd -P)

# Remove the paths of this machine, and the debug map of the linker (-S). The
# UUID of the binary is a hash that includes the paths in the debug map.
sep=$(printf '\037')
flags="--remap-path-prefix=$src=/src"
flags="$flags$sep--remap-path-prefix=$cargo_home=/cargo"
flags="$flags$sep--remap-path-prefix=$sysroot=/rust"
flags="$flags$sep-Clink-arg=-Wl,-S"

# `env -i`: no variable of the caller (RUSTFLAGS, CFLAGS, SDKROOT, ...) changes
# the build.
env -i PATH="$PATH" HOME="$HOME" CARGO_HOME="$cargo_home" \
    ${RUSTUP_HOME:+RUSTUP_HOME="$RUSTUP_HOME"} \
    ${RUSTUP_TOOLCHAIN:+RUSTUP_TOOLCHAIN="$RUSTUP_TOOLCHAIN"} \
    MACOSX_DEPLOYMENT_TARGET=11.0 \
    CARGO_ENCODED_RUSTFLAGS="$flags" \
    cargo build --locked --release --target-dir "$out/target" \
    -p fornace-receipt --features metal

cp "$out/target/release/fornace-receipt" "$out/fornace-receipt"
echo "commit  $commit"
echo "rust    $RUST"
echo "xcode   $(xcodebuild -version 2>/dev/null | tr '\n' ' ')SDK $(xcrun --show-sdk-version)"
echo "sha256  $(shasum -a 256 "$out/fornace-receipt" | cut -d' ' -f1)"
