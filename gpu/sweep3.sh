#!/bin/bash
# Sweep 3: history model + set-coverage loss (actual 1-2-3 inside the top 13). 3 seeds each; chosen by validation only.
cd "$(dirname "$0")/.."; export YOSO_ROOT="$(pwd -W)" PYTHONUTF8=1; PY=/c/Users/xyxkv/Desktop/kyotei/.venv/Scripts/python.exe
run() { echo "=== $*"; env "$@" HIST=1 HN=15 SEEDS=1,2,3 $PY gpu/train_nn.py 2>&1 | grep -v Warning | tail -4; }
run TAG=cov_l1 LAM=1.0
run TAG=cov_l3 LAM=3.0
echo "=== sweep3 done"
