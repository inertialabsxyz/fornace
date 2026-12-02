#!/usr/bin/env bash
# The full list of timed cases for runs.csv, in order of priority.
set -euo pipefail
cd "$(dirname "$0")"
for n in 1 16; do ./run.sh 64 64 $n on public 3; ./run.sh 64 64 $n on committed 3; ./run.sh 64 64 $n off public 3; done
for n in 1 16; do ./run.sh 896 896 $n on public 3; ./run.sh 896 896 $n on committed 3; done
for n in 1 16; do ./run.sh 4864 896 $n on public 3; ./run.sh 4864 896 $n on committed 3; ./run.sh 4864 896 $n off public 3; done
for n in 1 16; do ./run.sh 896 4864 $n on public 3; ./run.sh 896 4864 $n on committed 3; done
for w in public committed; do ./run.sh 4864 896 16 on $w 3 --scales; done
./run.sh 896 896 16 on public 3 --scales
