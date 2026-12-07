#!/bin/bash
# 直前情報 experiment, one heavy step at a time.
set -e
PY=/c/Users/xyxkv/Desktop/kyotei/.venv/Scripts/python.exe
echo "== prep $(date +%T)"; $PY gpu/prep_pv.py
echo "== network 30 seeds $(date +%T)"; DATA=lab_data_pv.npz HIST=1 HN=15 SEEDS=$(seq -s, 1 30) TAG=pv_hist $PY gpu/train_nn.py
echo "== LightGBM 9 seeds $(date +%T)"; $PY gpu/gbm_pv.py
echo "== done $(date +%T)"
