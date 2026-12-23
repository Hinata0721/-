"""Fit frozen model before 2026; no holdout or odds data passed to fit."""
from pathlib import Path
import argparse,json
import numpy as np
from model import fit
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('matrix');p.add_argument('artifact');p.add_argument('--cutoff',type=int,default=20260101);p.add_argument('--decay',type=float,default=1.);p.add_argument('--maxiter',type=int,default=95);a=p.parse_args()
    m=np.load(a.matrix);x,y=m['x'],m['y'];tr=y[:,0]<a.cutoff
    if not tr.any():raise ValueError('no training rows')
    print(f'Train: {tr.sum()}',flush=True)
    w=fit(x[tr],y[tr],maxiter=a.maxiter,decay=a.decay)
    Path(a.artifact).write_text(json.dumps({'trained_before':a.cutoff,'decay':a.decay,'maxiter':a.maxiter,'n':int(tr.sum()),'weights':w})+'\n')
