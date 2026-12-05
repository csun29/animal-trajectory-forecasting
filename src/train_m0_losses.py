"""Train M0 from scratch: one epoch = one pass through a fixed selected subset."""
import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from model_arch import PopulationGRU
from torch_dataset import GPSWindowDataset

ROOT=Path(__file__).resolve().parent.parent

def device():
    return torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

def normalize(x,t,y,s,ts):
    x=x.clone(); x[:,:,:2]/=s; x[:,:,2]/=ts
    return x,t/ts,y/s

def validate(model,loader,ids,dev,s,ts):
    model.eval(); sums={}; counts={}; offset=0
    with torch.no_grad():
        for x,t,y in loader:
            n=len(x); batch_ids=ids[offset:offset+n]; offset+=n
            x,t,y=normalize(x,t,y,s,ts)
            pred=model(x.to(dev),t.to(dev))
            err=torch.linalg.vector_norm(pred-y.to(dev),dim=-1).cpu().numpy()*s
            for a,e in zip(batch_ids,err):
                if a not in sums: sums[a]=[0.,0.];counts[a]=0
                sums[a][0]+=float(e.mean());sums[a][1]+=float(e[-1]);counts[a]+=1
    per={a:{'ade':v[0]/counts[a],'fde':v[1]/counts[a],'windows':counts[a]} for a,v in sums.items()}
    return float(np.mean([v['ade'] for v in per.values()])),float(np.mean([v['fde'] for v in per.values()])),per

def validation_indices(ds,max_per_gull,seed):
    # Entire 30-observation window must begin after 20% chronological cutoff.
    # Uses validation gulls only; no validation windows used during optimization.
    from collections import defaultdict
    by=defaultdict(list)
    for k,(segment,n) in enumerate(zip(ds.segments,ds.window_counts)):
        a=str(segment['animal_id'].iloc[0]); start=0 if k==0 else int(ds.cumulative_counts[k-1])
        by[a].append((segment,int(n),start))
    rng=np.random.default_rng(seed+100)
    out=[];ids=[]
    for a in sorted(by):
        rows=pd.concat([seg[['timestamp']] for seg,_,_ in by[a]],ignore_index=True)
        times=pd.to_datetime(rows['timestamp'],utc=True).sort_values().to_numpy(dtype='datetime64[ns]')
        cutoff=times[int(len(times)*0.20)]
        chunks=[]
        for seg,n,start in by[a]:
            st=pd.to_datetime(seg['timestamp'],utc=True).to_numpy(dtype='datetime64[ns]')
            first=int(np.searchsorted(st,cutoff,side='left'))
            if first<n:chunks.append(np.arange(start+first,start+n,dtype=np.int64))
        if not chunks:continue
        choices=np.concatenate(chunks)
        if max_per_gull and len(choices)>max_per_gull:
            choices=np.sort(rng.choice(choices,max_per_gull,replace=False))
        out.extend(choices.tolist());ids.extend([a]*len(choices))
    if not out:raise RuntimeError('No validation query windows')
    return out,ids

import pandas as pd

def compute_loss(pred, target, kind, delta, epsilon, lam, alpha, spatial_scale):
    diff = pred - target
    squared = diff.square().sum(dim=-1)
    if kind == 'mse':
        return torch.nn.functional.mse_loss(pred, target)
    # Spatial distances below are in normalized units.
    dist = torch.sqrt(squared.clamp_min(1e-12))
    if kind == 'ade':
        return dist.mean()
    if kind == 'huber':
        return torch.where(dist <= delta, 0.5 * squared, delta * (dist - 0.5 * delta)).mean()
    robust = torch.sqrt(squared + epsilon**2) - epsilon
    if kind == 'charbonnier':
        return robust.mean()
    if kind == 'ade_magnitude':
        endpoint_mag_error = (torch.linalg.vector_norm(pred[:, -1], dim=-1) -
                              torch.linalg.vector_norm(target[:, -1], dim=-1)).abs().mean()
        return dist.mean() + lam * endpoint_mag_error
    if kind == 'balanced_charbonnier':
        # Ground-truth regime is used for training loss only, never for prediction.
        endpoint_m = torch.linalg.vector_norm(target[:, -1], dim=-1) * spatial_scale
        boundaries = torch.tensor([100., 500., 2000., 10000.], device=target.device)
        regimes = torch.bucketize(endpoint_m.contiguous(), boundaries)
        per_window = robust.mean(dim=-1)
        present = torch.unique(regimes)
        balanced = torch.stack([per_window[regimes == k].mean() for k in present]).mean()
        return (1. - alpha) * per_window.mean() + alpha * balanced
    raise ValueError(f'Unknown loss: {kind}')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--indices',type=Path,required=True)
    p.add_argument('--loss',choices=['mse','ade','huber','charbonnier','ade_magnitude','balanced_charbonnier'],required=True)
    p.add_argument('--delta',type=float,default=0.05,help='Huber threshold, normalized spatial units')
    p.add_argument('--epsilon',type=float,default=0.01,help='Charbonnier smoothing, normalized spatial units')
    p.add_argument('--lam',type=float,default=0.25,help='ADE + movement magnitude coefficient')
    p.add_argument('--alpha',type=float,default=0.5,help='Movement-balanced mixing coefficient')
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--lr',type=float,default=0.001)
    p.add_argument('--hidden-size',type=int,default=128)
    p.add_argument('--seed',type=int,default=123)
    p.add_argument('--max-val-per-gull',type=int,default=1000,help='Fixed reproducible validation sample; 0 means full validation')
    p.add_argument('--out-dir',type=Path,required=True)
    args=p.parse_args()
    if args.delta<=0 or args.epsilon<=0 or args.lam<0 or not 0<=args.alpha<=1:
        p.error('delta and epsilon must be positive; lam >= 0; alpha between 0 and 1')
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f'Refusing to overwrite existing run: {args.out_dir}')
    args.out_dir.mkdir(parents=True,exist_ok=True)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    train_ds=GPSWindowDataset('train'); val_ds=GPSWindowDataset('val')
    indices=np.load(args.indices)
    if indices.ndim!=1 or len(np.unique(indices))!=len(indices) or indices.min()<0 or indices.max()>=len(train_ds):
        raise ValueError('Invalid indices or duplicates')
    scales=json.loads((ROOT/'data/processed/scaling.json').read_text())
    s=float(scales['spatial_scale']);ts=float(scales['temporal_scale'])
    val_idx,val_ids=validation_indices(val_ds,args.max_val_per_gull,args.seed)
    g=torch.Generator().manual_seed(args.seed)
    train_loader=DataLoader(Subset(train_ds,indices.tolist()),batch_size=args.batch_size,shuffle=True,generator=g,num_workers=0)
    val_loader=DataLoader(Subset(val_ds,val_idx),batch_size=args.batch_size,shuffle=False,num_workers=0)
    dev=device();model=PopulationGRU(hidden_size=args.hidden_size,num_layers=2).to(dev)
    optimizer=torch.optim.Adam(model.parameters(),lr=args.lr,weight_decay=1e-5)
    scheduler=torch.optim.lr_scheduler.MultiStepLR(optimizer,milestones=[5,10],gamma=0.3)
    history=[];best=float('inf')
    config={**vars(args),'indices':str(args.indices),'out_dir':str(args.out_dir),'device':str(dev),'training_windows':len(indices),'validation_windows':len(val_idx),'lr_schedule':{'type':'MultiStepLR','milestones':[5,10],'gamma':0.3}}
    (args.out_dir/'config.json').write_text(json.dumps(config,indent=2))
    for epoch in range(1,args.epochs+1):
        current_lr=optimizer.param_groups[0]['lr']
        model.train();total=0.;seen=0
        for x,t,y in train_loader:
            x,t,y=normalize(x,t,y,s,ts)
            optimizer.zero_grad(set_to_none=True)
            target=y.to(dev)
            pred=model(x.to(dev),t.to(dev))
            loss=compute_loss(pred,target,args.loss,args.delta,args.epsilon,args.lam,args.alpha,s)
            loss.backward();optimizer.step()
            total+=float(loss.item())*len(x);seen+=len(x)
        ade,fde,per=validate(model,val_loader,val_ids,dev,s,ts)
        record={'epoch':epoch,'learning_rate':current_lr,'train_loss_during_updates':total/seen,'val_macro_ade_m':ade,'val_macro_fde_m':fde}
        history.append(record)
        print(f'Epoch {epoch}/{args.epochs}: train {args.loss}={total/seen:.6f}, val ADE={ade:.2f} m, FDE={fde:.2f} m',flush=True)
        ckpt={'model_state_dict':model.state_dict(),'epoch':epoch,'hidden_size':args.hidden_size,'num_layers':2,'metrics':record,'per_animal':per}
        torch.save(ckpt,args.out_dir/'latest.pt')
        if ade<best:
            best=ade;torch.save(ckpt,args.out_dir/'best.pt')
        (args.out_dir/'history.json').write_text(json.dumps(history,indent=2))
        if epoch == 25 and args.epochs >= 25:
            import shutil
            shutil.copy2(args.out_dir/'best.pt', args.out_dir/'best_first25.pt')
        scheduler.step()
    print('Best validation ADE:',best)

if __name__=='__main__':main()
