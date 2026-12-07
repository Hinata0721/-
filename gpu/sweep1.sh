#!/bin/bash
# Sweep 1: bigger / deeper networks, 3 seeds each. Chosen later by validation fit only.
cd "$(dirname "$0")/.."; export YOSO_ROOT="$(pwd -W)" PYTHONUTF8=1; PY=/c/Users/xyxkv/Desktop/kyotei/.venv/Scripts/python.exe
run() { echo "=== $*"; env "$@" SEEDS=1,2,3 $PY gpu/train_nn.py 2>&1 | grep -v Warning | tail -4; }
run TAG=d128_l4 D=128 NL=4 LR=5e-4 PATIENCE=4
run TAG=d256_l4 D=256 NL=4 DROP=0.2 LR=3e-4 BATCH=1024 PATIENCE=4
run TAG=d128_l6 D=128 NL=6 DROP=0.15 LR=5e-4 PATIENCE=4
run TAG=d64_mr10 D=64 NL=3 MINRUNS=10
run TAG=d128_l4_wd D=128 NL=4 LR=5e-4 WD=1e-2 PATIENCE=4
echo "=== sweep1 done"
