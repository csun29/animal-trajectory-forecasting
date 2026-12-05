from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
p=Path(__file__).resolve().parent
d=pd.read_csv(p.parent/'results/report_figures/figure3_calibration_bins.csv')
plt.rcParams.update({'font.family':'serif','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(5.2,4.55))
ax.plot([0,1],[0,1],ls='--',lw=1.1,color='#777777',zorder=1)
for name,label,c,m,ls in [('Base MDN','Base MDN','#46566b','s','-'),('Movement-Aware MDN','Movement-Aware MDN','#b66c28','o','-'),('Coherent Movement-Aware MDN','Coherent Movement-Aware MDN','#23776e','^','-')]:
 g=d[d.model==name].sort_values('bin'); ax.plot(g.predicted,g.observed,label=label,color=c,marker=m,ms=4.2,lw=1.5,ls=ls,markerfacecolor='white',markeredgewidth=1.1,zorder=3)
ax.text(.035,.96,'Underestimation',transform=ax.transAxes,va='top',color='#666666',fontsize=9)
ax.text(.97,.055,'Overestimation',transform=ax.transAxes,ha='right',color='#666666',fontsize=9)
ax.text(.36,.405,'Perfect calibration',rotation=45,color='#666666',fontsize=8.5,ha='center',va='bottom',rotation_mode='anchor',bbox=dict(facecolor='white',edgecolor='none',pad=1))
ax.set(xlim=(0,1),ylim=(0,1),xlabel='Predicted probability of movement',ylabel='Actual frequency of movement')
ax.set_aspect('equal'); ax.set_xticks([0,.2,.4,.6,.8,1]); ax.set_yticks([0,.2,.4,.6,.8,1]); ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0)); ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0)); ax.grid(alpha=.14,lw=.6); ax.set_axisbelow(True)
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.16),ncol=2,frameon=False,fontsize=8.5,columnspacing=1.4,handlelength=2)
fig.subplots_adjust(left=.16,right=.96,top=.96,bottom=.23)
fig.savefig(p/'figure2_calibration.png',dpi=400,bbox_inches='tight',pad_inches=.08)
fig.savefig(p/'figure2_calibration.pdf',bbox_inches='tight',pad_inches=.08)
