#!/bin/bash
# Frozen model for the 2-week paper record (one heavy step at a time). Run from kyotei-lab with YOSO_ROOT set.
set -e
PY=/c/Users/xyxkv/Desktop/kyotei/.venv/Scripts/python.exe
echo "== prep $(date +%T)"; $PY gpu/prep_final.py
echo "== history $(date +%T)"; DATA=lab_data_final.npz OUTF=lab_hist_final.npz H=15 $PY gpu/prep_hist.py
echo "== network, 30 seeds $(date +%T)"
DATA=lab_data_final.npz HISTF=lab_hist_final.npz HIST=1 HN=15 SEEDS=$(seq -s, 1 30) TAG=final_hist SAVE_DIR=lab/models $PY gpu/train_nn.py
echo "== LightGBM, 9 seeds $(date +%T)"; $PY gpu/train_gbm_final.py
echo "== done $(date +%T)"
