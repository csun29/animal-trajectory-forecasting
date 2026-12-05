#!/usr/bin/env python3
"""Verify fixed data splits, manifests and normalization."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'artifacts/manifests'
split=pd.read_csv(p/'animal_splits.csv',dtype={'animal_id':str})
train=pd.read_csv(p/'train_windows.csv',dtype={'animal_id':str})
query=pd.read_csv(p/'validation_query.csv',dtype={'animal_id':str})
support=pd.read_csv(p/'validation_support.csv',dtype={'animal_id':str})
sets={k:set(split.loc[split.split.eq(k),'animal_id']) for k in ('train','val','test')}
assert [len(sets[k]) for k in ('train','val','test')]==[90,19,20]
assert not (sets['train']&sets['val'] or sets['train']&sets['test'] or sets['val']&sets['test'])
assert len(train)==500000 and len(query)==18728 and len(support)==608
assert set(train.animal_id)==sets['train'] and set(query.animal_id)==sets['val'] and set(support.animal_id)==sets['val']
assert not set(query.start_row)&set(support.start_row)
assert train.start_row.is_unique and query.start_row.is_unique and support.start_row.is_unique
assert (support.groupby('animal_id').size()==32).all()
scale=json.loads((ROOT/'artifacts/scalers/normalization.json').read_text())
assert np.isclose(scale['spatial_scale_m'],14528.2958984375)
assert np.isclose(scale['temporal_scale_hours'],6.355278015136719)
print(json.dumps({'status':'PASS','split_counts':{k:len(v) for k,v in sets.items()},'train_windows':len(train),'validation_queries':len(query),'validation_support':len(support),'scales':scale},indent=2))
