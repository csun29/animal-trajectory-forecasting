import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
from torch_dataset import GPSWindowDataset
from train_m0_losses import normalize
from geographic_inputs import endpoints
from train_base_mdn import BaseMDN
from movement_aware_mdn import MovementAwareMDN
from coherent_movement_aware_mdn import CoherentMovementAwareMDN
from evaluate_movement_aware_mdn import sample_positions_cpu as sample_joint
from evaluate_coherent_movement_aware_mdn import sample_positions_cpu as sample_coherent

def main():
    torch.set_num_threads(4)
    torch.manual_seed(123)
    out=ROOT/'results/report_figures'; out.mkdir(parents=True,exist_ok=True)
    q=pd.read_csv(ROOT/'artifacts/manifests/validation_query.csv',dtype={'animal_id':str})
    sup=pd.read_csv(ROOT/'artifacts/manifests/validation_support.csv',dtype={'animal_id':str})
    ix=q.dataset_index.to_numpy(); ids=q.animal_id.to_numpy()
    assert len(q)==18728 and q.animal_id.nunique()==19 and q.dataset_index.is_unique
    assert len(sup)==608 and (sup.groupby('animal_id').size()==32).all()
    assert not set(ix)&set(sup.dataset_index)
    ds=GPSWindowDataset('val'); assert len(ds)==1092702
    def check_manifest(frame):
        for row in frame.itertuples():
            i=row.dataset_index; j=np.searchsorted(ds.cumulative_counts,i,side='right')
            assert str(ds.segments[j].animal_id.iloc[0])==row.animal_id
    check_manifest(q); check_manifest(sup)
    def get(indices): return tuple(torch.stack(a) for a in zip(*(ds[int(i)] for i in indices)))
    X,T,Y=get(ix); scales=json.loads((ROOT/'data/processed/scaling.json').read_text()); s,ts=scales['spatial_scale'],scales['temporal_scale']
    assert np.isclose(s,14528.2958984375) and np.isclose(ts,6.355278015136719)
    x,t,y=normalize(X,T,Y,s,ts); target=Y.numpy(); history=X.numpy()[:,:,:2]
    inc=np.diff(np.concatenate([np.zeros((len(q),1,2)),target],axis=1),axis=1)
    moving=np.linalg.norm(inc,axis=-1)>100; count=moving.sum(1)
    def load(path): return torch.load(ROOT/'results'/path,map_location='cpu',weights_only=False)
    geo=endpoints(ds,ix)
    rows=[]; raw=[]
    fig,ax=plt.subplots(figsize=(4.8,4.2))
    ax.plot([0,1],[0,1],ls='--',color='gray',label='Perfect calibration')
    specs=[('Base MDN','base_mdn/latest.pt',25),('Movement-Aware MDN','movement_aware_mdn/best.pt',24),('Coherent Movement-Aware MDN','coherent_movement_aware_mdn/best.pt',19)]
    for name,path,epoch in specs:
        c=load(path); assert c['epoch']==epoch
        if name=='Base MDN':
            m=BaseMDN(hidden=int(c['hidden_size']),geo_hidden=int(c['geo_hidden']),components=int(c['components'])); m.load_state_dict(c['model_state_dict']); g=(geo-np.asarray(c['geo_mean'],np.float32))/np.asarray(c['geo_std'],np.float32)
        else:
            m=MovementAwareMDN() if name=='Movement-Aware MDN' else CoherentMovementAwareMDN(); m.load_state_dict(c['model']); g=(geo-np.asarray(c['geo_mean_deg'],np.float32))/np.asarray(c['geo_std_deg'],np.float32)
        m.eval(); gen=torch.Generator().manual_seed(123); prob=[]
        with torch.no_grad():
            for lo in range(0,len(q),64):
                hi=min(lo+64,len(q)); z=m(x[lo:hi],t[lo:hi],torch.from_numpy(g[lo:hi]))
                if name=='Base MDN':
                    logits,mu,sd=z; k=torch.multinomial(logits.softmax(-1),128,replacement=True,generator=gen); b=torch.arange(hi-lo)[:,None]; samples=mu[b,k]+sd[b,k]*torch.randn((hi-lo,128,6,2),generator=gen)
                else: samples=(sample_joint if name=='Movement-Aware MDN' else sample_coherent)(z,128,gen)
                increments=torch.diff(samples,dim=2,prepend=torch.zeros_like(samples[:,:,:1,:]))
                prob.append((torch.linalg.vector_norm(increments,dim=-1)*s>100).float().mean(1).numpy())
        prob=np.concatenate(prob)
        assert prob.shape==moving.shape and np.isfinite(prob).all()
        frame=pd.DataFrame({'animal_id':np.repeat(ids,6),'dataset_index':np.repeat(ix,6),'horizon':np.tile(np.arange(1,7),len(ix)),'model':name,'probability':prob.ravel(),'observed':moving.ravel().astype(int)})
        raw.append(frame)
        frame['bin']=np.minimum((frame.probability*10).astype(int),9)
        stats=frame.groupby('bin').agg(predicted=('probability','mean'),observed=('observed','mean'),count=('observed','size')).reset_index()
        stats['model']=name; rows.append(stats)
        ax.plot(stats.predicted,stats.observed,marker='o',ms=4,label=name)
        print(name, 'Brier score (pooled):',np.mean((prob-moving)**2),flush=True)
    from matplotlib.ticker import PercentFormatter
    ax.set(xlim=(0,1),ylim=(0,1),xlabel='Predicted movement probability',ylabel='Observed movement frequency')
    ax.xaxis.set_major_formatter(PercentFormatter(1)); ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_aspect('equal'); ax.legend(frameon=False,fontsize=8); fig.tight_layout()
    fig.savefig(out/'figure3_calibration.pdf',bbox_inches='tight'); fig.savefig(out/'figure3_calibration.png',dpi=350,bbox_inches='tight'); plt.close(fig)
    pd.concat(rows,ignore_index=True).to_csv(out/'figure3_calibration_bins.csv',index=False)
    pd.concat(raw,ignore_index=True).to_csv(out/'figure3_calibration_predictions.csv.gz',index=False,compression='gzip')
if __name__=='__main__': main()
