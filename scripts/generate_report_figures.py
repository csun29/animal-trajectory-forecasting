import sys, json, copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
from torch_dataset import GPSWindowDataset
from train_m0_losses import normalize, compute_loss
from geographic_inputs import endpoints
from model_arch import PopulationGRU
from train_m2_profile import M2, profile_from_indices
from train_base_mdn import BaseMDN
from movement_aware_mdn import MovementAwareMDN
from coherent_movement_aware_mdn import CoherentMovementAwareMDN
from evaluate_movement_aware_mdn import sample_positions_cpu as sample_joint
from evaluate_coherent_movement_aware_mdn import sample_positions_cpu as sample_coherent, geometric_median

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
    regimes={'Fully stationary':count==0,'Mostly stationary':(count>=1)&(count<=2),'Mixed (3 moving)':count==3,'Mostly moving':(count>=4)&(count<=5),'Fully moving':count==6,'Movement initiation':((~moving[:,:-1])&moving[:,1:]).any(1),'Movement cessation':(moving[:,:-1]&(~moving[:,1:])).any(1)}
    # Select representative windows solely from observed/target geometry, before model inference.
    chosen=[]
    for mask in [count==0,(count>0)&(count<6),count==6]:
        cand=np.flatnonzero(mask); length=np.linalg.norm(inc[cand],axis=-1).sum(1)
        chosen.append(int(cand[np.argmin(abs(length-np.median(length)))]))
    def load(path): return torch.load(ROOT/'results'/path,map_location='cpu',weights_only=False)
    def backbone():
        c=load('m0/best.pt'); m=PopulationGRU(c.get('hidden_size',128),c.get('num_layers',2)); m.load_state_dict(c['model_state_dict']); return m.eval()
    def predict(m,indices):
        with torch.no_grad(): return torch.cat([m(x[a],t[a]) for a in np.array_split(indices,max(1,int(np.ceil(len(indices)/256))))]).numpy()*s
    allix=np.arange(len(q)); base=backbone(); preds={'M0':predict(base,allix)}
    c=load('m2/best.pt'); assert c['epoch']==11
    m2=M2(backbone(),bottleneck=c['bottleneck']); m2.profile.load_state_dict(c['profile_state_dict']); m2.adapter.load_state_dict(c['adapter_state_dict']); m2.eval()
    profiles={a: ((profile_from_indices(ds, sup.loc[sup.animal_id==a,'dataset_index'].to_numpy())-c['feature_mean'])/c['feature_std']).astype(np.float32) for a in sorted(set(ids))}
    features=torch.from_numpy(np.stack([profiles[a] for a in ids]))
    with torch.no_grad(): preds['M2']=torch.cat([m2(x[j:j+256],t[j:j+256],features[j:j+256]) for j in range(0,len(q),256)]).numpy()*s
    preds['M1']=np.empty_like(target); preds['M3']=np.empty_like(target)
    affine=pd.read_csv(ROOT/'results/m3/per_gull.csv',dtype={'animal_id':str}).set_index('animal_id')
    for i,a in enumerate(sorted(set(ids))):
        j=np.flatnonzero(ids==a); m=copy.deepcopy(base).train(); opt=torch.optim.Adam(m.parameters(),lr=1e-5,weight_decay=1e-5)
        sx,st,sy=normalize(*get(sup.loc[sup.animal_id==a,'dataset_index']),s,ts)
        rng=np.random.default_rng(123+10000+i)
        for _ in range(5):
            k=torch.as_tensor(rng.choice(32,size=32,replace=True)); opt.zero_grad(); loss=compute_loss(m(sx[k],st[k]),sy[k],'charbonnier',.05,.01,.25,.5,s); loss.backward(); opt.step()
        preds['M1'][j]=predict(m.eval(),j)
        r=affine.loc[a]; preds['M3'][j]=preds['M0'][j]*np.array([r.scale_east,r.scale_north])+s*np.array([r.offset_east,r.offset_north])
    examples={}; geo=endpoints(ds,ix)
    specs=[('Base MDN','base_mdn/latest.pt',25),('Movement-Aware MDN','movement_aware_mdn/best.pt',24),('Coherent Movement-Aware MDN','coherent_movement_aware_mdn/best.pt',19)]
    for name,path,epoch in specs:
        c=load(path); assert c['epoch']==epoch
        if name=='Base MDN':
            m=BaseMDN(hidden=int(c['hidden_size']),geo_hidden=int(c['geo_hidden']),components=int(c['components'])); m.load_state_dict(c['model_state_dict']); g=(geo-np.asarray(c['geo_mean'],np.float32))/np.asarray(c['geo_std'],np.float32)
        else:
            m=MovementAwareMDN() if name=='Movement-Aware MDN' else CoherentMovementAwareMDN(); m.load_state_dict(c['model']); g=(geo-np.asarray(c['geo_mean_deg'],np.float32))/np.asarray(c['geo_std_deg'],np.float32)
        m.eval(); gen=torch.Generator().manual_seed(123); pred=[]; ex={}
        with torch.no_grad():
            for lo in range(0,len(q),64):
                hi=min(lo+64,len(q)); z=m(x[lo:hi],t[lo:hi],torch.from_numpy(g[lo:hi]))
                if name=='Base MDN':
                    logits,mu,sd=z; k=torch.multinomial(logits.softmax(-1),128,replacement=True,generator=gen); b=torch.arange(hi-lo)[:,None]; samples=mu[b,k]+sd[b,k]*torch.randn((hi-lo,128,6,2),generator=gen)
                else: samples=(sample_joint if name=='Movement-Aware MDN' else sample_coherent)(z,128,gen)
                med=geometric_median(samples,20)*s; pred.append(med.numpy())
                for j in chosen:
                    if lo<=j<hi: ex[j]=samples[j-lo].numpy()*s
        preds[name]=np.concatenate(pred); examples[name]=ex
    errors=pd.DataFrame({n:np.linalg.norm(p-target,axis=-1).mean(1) for n,p in preds.items()}); errors['animal_id']=ids
    macro=errors.groupby('animal_id').mean().mean(); print('Recomputed macro ADE:',macro.to_dict())
    expected={'M0':1680.55,'M1':1680.51,'M2':1679.979,'M3':1688.312,'Base MDN':1672.800,'Movement-Aware MDN':1657.406,'Coherent Movement-Aware MDN':1651.693}
    for n,v in expected.items():
        if abs(macro[n]-v)>2: raise RuntimeError(f'{n}: reproduced ADE {macro[n]} differs from archived {v}; investigate before plotting')
    errors.insert(0,'dataset_index',ix); errors.to_csv(out/'window_errors.csv',index=False)
    names=list(preds)[1:]; rows=[]
    for label,mask in regimes.items():
        a=errors.loc[mask,['animal_id']+list(preds)].groupby('animal_id').mean().mean(); rows.append({'regime':label,'windows':int(mask.sum()),'gulls':len(set(ids[mask])),**{n:100*(a.M0-a[n])/a.M0 for n in names}})
    df=pd.DataFrame(rows); df.to_csv(out/'figure2_data.csv',index=False)
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(7.2,3.3)); values=df[names].to_numpy(); lim=max(abs(values).max(),.01); im=ax.imshow(values,cmap='RdBu',norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),aspect='auto')
    ax.set_xticks(range(len(names)),names,rotation=25,ha='right'); ax.set_yticks(range(len(df)),[f'{r.regime} ({r.windows:,})' for r in df.itertuples()]);
    for i in range(len(df)):
        for j in range(len(names)): ax.text(j,i,f'{values[i,j]:+.1f}',ha='center',va='center',color='white' if abs(values[i,j])>.65*lim else 'black',fontsize=8)
    fig.colorbar(im,ax=ax,label='ADE reduction vs. M0 (%)'); fig.tight_layout(); save(fig,out/'figure2_behavior')
    fig,axs=plt.subplots(3,3,figsize=(7.2,6.2)); origin=np.zeros((1,2))
    for i,j in enumerate(chosen):
        paths=[history[j],target[j]]+[examples[n][j][:24].reshape(-1,2) for n,_,_ in specs]+[preds[n][j] for n,_,_ in specs]; pts=np.concatenate(paths)/1000; low=pts.min(0); high=pts.max(0); center=(low+high)/2; radius=max((high-low).max()*.55,.1)
        for k,(n,_,_) in enumerate(specs):
            ax=axs[i,k]
            for p in examples[n][j][:24]: ax.plot(* (np.vstack([origin,p])/1000).T,color='#5079a4',alpha=.18,lw=.6)
            ax.plot(*(history[j]/1000).T,color='black',lw=1.1,label='History'); ax.plot(*(np.vstack([origin,target[j]])/1000).T,color='#b44d42',lw=1.5,ls='--',label='Ground truth'); ax.plot(*(np.vstack([origin,preds[n][j]])/1000).T,color='#287b60',lw=1.5,label='Median'); ax.set_xlim(center[0]-radius,center[0]+radius); ax.set_ylim(center[1]-radius,center[1]+radius); ax.set_aspect('equal'); ax.tick_params(labelsize=7)
            if i==0: ax.set_title(n,fontsize=9)
            if k==0: ax.set_ylabel(['Stationary','Mixed','Moving'][i]+'\nNorth (km)')
            if i==2: ax.set_xlabel('East (km)')
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([0],[0],color='black',label='History'),Line2D([0],[0],color='#b44d42',ls='--',label='Ground truth'),Line2D([0],[0],color='#5079a4',label='Samples'),Line2D([0],[0],color='#287b60',label='Median')],loc='lower center',ncol=4,frameon=False); fig.tight_layout(rect=(0,.05,1,1)); save(fig,out/'figure3_trajectories')
    q.iloc[chosen].to_csv(out/'figure3_selected_windows.csv',index=False)
    np.savez_compressed(out/'figure3_data.npz',history=history[chosen],target=target[chosen],**{n.replace(' ','_')+'_samples':np.stack([examples[n][j] for j in chosen]) for n,_,_ in specs},**{n.replace(' ','_')+'_median':preds[n][chosen] for n,_,_ in specs})

def save(fig,path):
    fig.savefig(path.with_suffix('.pdf'),bbox_inches='tight'); fig.savefig(path.with_suffix('.png'),dpi=350,bbox_inches='tight'); plt.close(fig)
if __name__=='__main__': main()
