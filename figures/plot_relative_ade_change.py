from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm, LinearSegmentedColormap
D=Path(__file__).parent
d=pd.read_csv(D.parent/'results/report_figures/figure2_data.csv').iloc[:5]
assert d.windows.sum()==18728
names=['M1','M2','M3','Base MDN','Movement-Aware MDN','Coherent Movement-Aware MDN']; v=-d[names].to_numpy()
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],'font.size':10,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(7.2,2.65)); cmap=LinearSegmentedColormap.from_list('div',['#28627e','#f8f7f3','#963e37']); norm=SymLogNorm(linthresh=1,vmin=-32,vmax=32,base=10)
im=ax.imshow(v,cmap=cmap,norm=norm,aspect='auto'); ax.set_xticks(range(6),['M1','M2','M3','Base\nMDN','Movement-\nAware','Coherent Movement-\nAware MDN']); ax.xaxis.tick_top(); ax.tick_params(length=0,pad=6)
ax.set_yticks(range(5),[f'{a} ({b})' for a,b in zip(['Fully stationary','Mostly stationary','Mixed','Mostly moving','Fully moving'],['0','1–2','3','4–5','6'])]); ax.set_ylabel('Movement regime (moving steps)')
for i in range(5):
 for j in range(6):
  val=v[i,j]; lum=np.dot(cmap(norm(val))[:3],[.2126,.7152,.0722]); ax.text(j,i,f'{val:+.1f}' if abs(val)>=.05 else '0.0',ha='center',va='center',color='white' if lum<.52 else '#202020',fontsize=10)
ax.set_xticks(np.arange(-.5,6,1),minor=True); ax.set_yticks(np.arange(-.5,5,1),minor=True); ax.grid(which='minor',color='white',linewidth=1.3); ax.tick_params(which='minor',length=0); ax.axvline(2.5,color='white',lw=3)
for s in ax.spines.values(): s.set_visible(False)
cb=fig.colorbar(im,ax=ax,fraction=.04,pad=.025,ticks=[-30,-10,-1,0,1,10,30]); cb.set_label('Relative ADE change (%)'); cb.ax.tick_params(labelsize=8); cb.outline.set_linewidth(.5); fig.tight_layout()
for ext in ['png','pdf']: fig.savefig(D/f'figure1_relative_ade_change.{ext}',dpi=400,bbox_inches='tight',pad_inches=.08)
