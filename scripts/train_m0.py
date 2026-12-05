#!/usr/bin/env python3
"""Train the population GRU using fixed validation queries."""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import train_m0_losses as original

def fixed_validation_queries(ds,max_per_gull,seed):
    with np.load(ROOT/'reference/split_support_32.npz',allow_pickle=False) as z:
        ix=np.asarray(z['query_indices'],dtype=np.int64)
        ids=np.asarray(z['query_animal_ids']).astype(str).tolist()
    if len(ix)!=18728 or len(ds)!=1092702:raise ValueError('Fixed validation index mapping changed')
    return ix.tolist(),ids

original.validation_indices=fixed_validation_queries
if __name__=='__main__':
    args=sys.argv[1:]
    if '--indices' not in args:args=['--indices',str(ROOT/'data/selected/random_500000.npy')]+args
    if '--loss' not in args:args=['--loss','charbonnier']+args
    if '--epochs' not in args:args=['--epochs','50']+args
    if '--out-dir' not in args:args=['--out-dir',str(ROOT/'reproduced/m0')]+args
    sys.argv=[sys.argv[0]]+args
    original.main()
