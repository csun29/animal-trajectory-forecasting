"""Evaluate all forecasting models on matched chronological test windows."""
import argparse, copy, json, random, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'src'))
from torch_dataset import GPSWindowDataset
from model_arch import PopulationGRU
from train_m0_losses import normalize, compute_loss, device
from train_m2_profile import M2, chronological_index, profile_from_indices, FEATURE_NAMES
from geographic_inputs import endpoints, WithGeo
from train_base_mdn import BaseMDN
from movement_aware_mdn import MovementAwareMDN
from coherent_movement_aware_mdn import CoherentMovementAwareMDN
from evaluate_movement_aware_mdn import sample_positions_cpu as joint_sample
from coherent_decoding import sample_positions_cpu as coherent_sample, geometric_median

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out-dir',type=Path,default=ROOT/'results/test_evaluation_reproduced')
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    random.seed(123); np.random.seed(123); torch.manual_seed(123)
    res=ROOT/'results'; original=res/'coherent_movement_aware_mdn_test'
    ds=GPSWindowDataset('test'); animal,early,later=chronological_index(ds)
    manifest=pd.read_csv(original/'test_query_manifest.csv',dtype={'animal_id':str})
    ix=manifest.dataset_index.to_numpy(dtype=np.int64)
    assert len(ix)==20000 and len(set(ix))==20000 and ix.min()>=0 and ix.max()<len(ds)
    assert np.array_equal(animal[ix],manifest.animal_id.to_numpy())
    gulls=sorted(manifest.animal_id.unique()); assert len(gulls)==20
    # Match fixed protocol: sort eligible support by target end time, then index.
    endtimes=np.empty(len(ds),dtype='datetime64[ns]'); offset=0
    for seg,n in zip(ds.segments,ds.window_counts):
        endtimes[offset:offset+n]=pd.to_datetime(seg.timestamp).to_numpy(dtype='datetime64[ns]')[29:29+n]; offset+=n
    support={}
    for a in gulls:
        e=np.flatnonzero((animal==a)&early)
        if len(e)<32: raise ValueError(f'{a}: insufficient early support')
        e=e[np.lexsort((e,endtimes[e]))]; support[a]=e[np.linspace(0,len(e)-1,32,dtype=int)]
    matched=manifest.loc[later[ix]].reset_index(drop=True)
    assert set(matched.animal_id)==set(gulls)
    print('Original queries:',len(manifest),'Matched later queries:',len(matched),flush=True)
    print(matched.groupby('animal_id').size().to_string(),flush=True)
    paths={'M0':res/'m0/best.pt','M2':res/'m2/best.pt','Base MDN':res/'base_mdn/latest.pt','Movement-Aware MDN':res/'movement_aware_mdn/best.pt','Coherent Movement-Aware MDN':res/'coherent_movement_aware_mdn/best.pt'}
    checkpoints={k:torch.load(v,map_location='cpu',weights_only=False) for k,v in paths.items()}
    for k,ep in zip(paths,[46,11,25,24,19]):
        if int(checkpoints[k]['epoch'])!=ep: raise ValueError(f'{k}: unexpected epoch')
    scales=json.loads((ROOT/'data/processed/scaling.json').read_text()); s=float(scales['spatial_scale']); ts=float(scales['temporal_scale']); dev=device()
    print('Checkpoints verified by epoch; device:',dev,flush=True)
    if args.dry_run: return
    args.out_dir.mkdir(parents=True,exist_ok=False)
    matched.to_csv(args.out_dir/'test_query_manifest.csv',index=False)
    pd.DataFrame([(a,int(i)) for a in gulls for i in support[a]],columns=['animal_id','dataset_index']).to_csv(args.out_dir/'test_support_manifest.csv',index=False)
    baseck=checkpoints['M0']; base=PopulationGRU(hidden_size=int(baseck.get('hidden_size',128)),num_layers=int(baseck.get('num_layers',2))).to(dev); base.load_state_dict(baseck['model_state_dict']); base.eval()
    m2ck=checkpoints['M2']; assert list(m2ck['feature_names'])==FEATURE_NAMES
    m2=M2(copy.deepcopy(base),bottleneck=int(m2ck['bottleneck'])).to(dev); m2.profile.load_state_dict(m2ck['profile_state_dict']); m2.adapter.load_state_dict(m2ck['adapter_state_dict']); m2.eval()
    rows=[]
    def record(name,indices,ids,err):
        err=err.detach().cpu().numpy() if torch.is_tensor(err) else err
        rows.extend((name,int(i),str(a),float(e.mean()),float(e[-1])) for i,a,e in zip(indices,ids,err))
    for j,a in enumerate(gulls):
        q=matched.loc[matched.animal_id==a,'dataset_index'].to_numpy(dtype=np.int64)
        x,t,y=map(torch.stack,zip(*(ds[int(i)] for i in support[a])))
        x,t,y=[v.to(dev) for v in normalize(x,t,y,s,ts)]
        m1=copy.deepcopy(base); m1.train(); opt=torch.optim.Adam(m1.parameters(),lr=1e-5,weight_decay=1e-5)
        rng=np.random.default_rng(123+10000+j)
        for _ in range(5):
            take=torch.as_tensor(rng.choice(32,32,replace=True),device=dev); opt.zero_grad(set_to_none=True)
            loss=compute_loss(m1(x[take],t[take]),y[take],'charbonnier',.05,.01,.25,.5,s); loss.backward(); opt.step()
        m1.eval()
        with torch.no_grad(): frozen=base(x,t)
        scale=torch.nn.Parameter(torch.ones(2,device=dev)); bias=torch.nn.Parameter(torch.zeros(2,device=dev)); opt=torch.optim.Adam([scale,bias],lr=1e-4,weight_decay=0)
        rng=np.random.default_rng(123+10000+j)
        for _ in range(100):
            take=torch.as_tensor(rng.choice(32,64,replace=True),device=dev); opt.zero_grad(set_to_none=True)
            loss=compute_loss(frozen[take]*scale+bias,y[take],'charbonnier',.05,.01,.25,.5,s); loss.backward(); opt.step()
        profile=(profile_from_indices(ds,support[a])-np.asarray(m2ck['feature_mean']))/np.asarray(m2ck['feature_std']); profile=torch.as_tensor(profile,dtype=torch.float32,device=dev)
        offset=0
        with torch.no_grad():
            for x,t,y in DataLoader(Subset(ds,q.tolist()),batch_size=256,shuffle=False):
                n=len(x); indices=q[offset:offset+n]; offset+=n; ids=[a]*n
                xx,tt,yy=[v.numpy().astype(np.float64) for v in (x,t,y)]
                dt=-xx[:,-2,2]; assert np.all(dt>0)
                record('Stationary',indices,ids,np.linalg.norm(yy,axis=-1))
                record('Constant Velocity',indices,ids,np.linalg.norm((-xx[:,-2,:2]/dt[:,None])[:,None,:]*tt[:,:,None]-yy,axis=-1))
                x,t,y=[v.to(dev) for v in normalize(x,t,y,s,ts)]; pred=base(x,t)
                for name,z in [('M0',pred),('M1',m1(x,t)),('M2',m2(x,t,profile.expand(n,-1))),('M3',pred*scale+bias)]:
                    record(name,indices,ids,torch.linalg.vector_norm(z-y,dim=-1)*s)
        print('Deterministic models:',a,flush=True)
    # Reproduce original coherent sampling order on all original queries, then filter.
    # Use identical order for other MDNs, so the matched subset has fixed draws.
    keep=set(matched.dataset_index); ids=manifest.animal_id.to_numpy()
    for name in ['Base MDN','Movement-Aware MDN','Coherent Movement-Aware MDN']:
        ck=checkpoints[name]
        if name=='Base MDN':
            model=BaseMDN(hidden=int(ck['hidden_size']),geo_hidden=int(ck['geo_hidden']),components=int(ck['components'])); model.load_state_dict(ck['model_state_dict']); gm,gs=ck['geo_mean'],ck['geo_std']
        else:
            assert int(ck['seed'])==123 and np.isclose(ck['spatial_scale_m'],s) and np.isclose(ck['temporal_scale_hours'],ts)
            model=MovementAwareMDN() if name=='Movement-Aware MDN' else CoherentMovementAwareMDN(); model.load_state_dict(ck['model']); gm,gs=ck['geo_mean_deg'],ck['geo_std_deg']
        model.to(dev).eval(); geo=(endpoints(ds,ix)-np.asarray(gm,dtype=np.float32))/np.asarray(gs,dtype=np.float32)
        generator=torch.Generator(device='cpu').manual_seed(123); offset=0; all_errors=[]
        with torch.no_grad():
            for x,t,y,g in DataLoader(WithGeo(ds,ix,geo),batch_size=64,shuffle=False,num_workers=0):
                n=len(x); indices=ix[offset:offset+n]; batch_ids=ids[offset:offset+n]; offset+=n
                x,t,y=normalize(x,t,y,s,ts); out=model(x.to(dev),t.to(dev),g.to(dev))
                if name=='Base MDN':
                    logits,mu,sd=[v.cpu() for v in out]; k=torch.multinomial(logits.softmax(-1),128,replacement=True,generator=generator); b=torch.arange(n)[:,None]; samples=mu[b,k]+sd[b,k]*torch.randn((n,128,6,2),generator=generator)
                else: samples=(joint_sample if name=='Movement-Aware MDN' else coherent_sample)(out,128,generator)
                err=torch.linalg.vector_norm(geometric_median(samples,20)-y.cpu(),dim=-1)*s
                mask=np.array([i in keep for i in indices]); record(name,indices[mask],batch_ids[mask],err[mask]); all_errors.extend(zip(err.mean(1).tolist(),err[:,-1].tolist()))
        if name=='Coherent Movement-Aware MDN' and (original/'per_window.csv').is_file():
            old=pd.read_csv(original/'per_window.csv'); assert np.array_equal(old.dataset_index.to_numpy(),ix)
            delta=np.abs(np.asarray(all_errors)-old[['ade_median_m','fde_median_m']].to_numpy()); print('Coherent original maximum absolute error difference (m):',delta.max(),flush=True)
            if delta.max()>1: raise RuntimeError('Original coherent evaluation differs by >1 m; investigate device/checkpoint before reporting')
        elif name=='Coherent Movement-Aware MDN':
            print('Optional reference per-window comparison skipped (reference CSV not distributed).',flush=True)
        print('Completed',name,flush=True)
    frame=pd.DataFrame(rows,columns=['model','dataset_index','animal_id','ade_m','fde_m']); assert len(frame)==9*len(matched) and not frame.duplicated(['model','dataset_index']).any()
    per=frame.groupby(['model','animal_id']).agg(windows=('ade_m','size'),ade_m=('ade_m','mean'),fde_m=('fde_m','mean')).reset_index(); summary=per.groupby('model').agg(gulls=('animal_id','size'),windows=('windows','sum'),ade_m=('ade_m','mean'),fde_m=('fde_m','mean')).reset_index()
    frame.to_csv(args.out_dir/'per_window.csv',index=False); per.to_csv(args.out_dir/'per_gull.csv',index=False); summary.to_csv(args.out_dir/'summary.csv',index=False)
    print(summary.to_string(index=False),flush=True)
if __name__=='__main__': main()
