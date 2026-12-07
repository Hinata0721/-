#!/bin/bash
# Walk-forward out-of-sample predictions of the history model for 2023-01..2025-06 (half-year blocks).
# Each block: train on everything before the 3 months preceding it, early-stop on those 3 months, predict the block.
cd "$(dirname "$0")/.."; export YOSO_ROOT="$(pwd -W)" PYTHONUTF8=1; PY=/c/Users/xyxkv/Desktop/kyotei/.venv/Scripts/python.exe
run() { echo "=== $1 $2"; TAG=wf_$1 WF=$2 HIST=1 HN=15 SEEDS=1,2,3,4,5 $PY gpu/train_nn.py 2>&1 | grep -v Warning | tail -2; }
run 2025h1 2024-10-01,2025-01-01,2025-06-30
run 2024h2 2024-04-01,2024-07-01,2024-12-31
run 2024h1 2023-10-01,2024-01-01,2024-06-30
run 2023h2 2023-04-01,2023-07-01,2023-12-31
run 2023h1 2022-10-01,2023-01-01,2023-06-30
echo "=== walkforward done"
