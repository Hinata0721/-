#!/bin/bash
# Sweep 2: race-history model (each racer's last N starts, only from days before the race). 3 seeds each; chosen by validation fit only.
cd "$(dirname "$0")/.."; export YOSO_ROOT="$(pwd -W)" PYTHONUTF8=1; PY=/c/Users/xyxkv/Desktop/kyotei/.venv/Scripts/python.exe
run() { echo "=== $*"; env "$@" HIST=1 SEEDS=1,2,3 $PY gpu/train_nn.py 2>&1 | grep -v Warning | tail -4; }
run TAG=hist_h30
run TAG=hist_h15 HN=15
run TAG=hist_h30_big HD=96 HL=3
run TAG=hist_h30_slow LR=5e-4 PATIENCE=4
echo "=== sweep2 done"
