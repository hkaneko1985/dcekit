"""Data-only distribution figures for the manuscript and S1."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9.2,'axes.labelsize':9.5,
'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
'axes.edgecolor':'#77848c','xtick.labelsize':8.8,'ytick.labelsize':8.8,'text.color':'#142936',
'axes.labelcolor':'#142936','xtick.color':'#324754','ytick.color':'#324754',
'legend.fontsize':9,'pdf.fonttype':42})
labels=['Screen','Point-7 mix','Pair mix']
methods=['Screen','Point7','Pair']
palette=['#223F68','#B54A14','#007366']
styles=['-',(0,(4,2)),(0,(1.2,1.1))]
out = Path('artwork')
out.mkdir(exist_ok=True)
def save(f,i):
    for ext in ('png','pdf'):
        f.savefig(out/f'Figure_{i}.{ext}',dpi=400,facecolor='white',metadata={'Creator':'Matplotlib'})
    plt.close(f)
def style(a,title):
    a.set_title(title,weight='bold',fontsize=9.8,pad=9,loc='left')
    a.set_axisbelow(True)
    a.grid(color='#dce4ea',axis='y',lw=.55)
    a.tick_params(length=3)
d = pd.read_csv('paired/profiles.csv')
f,(a,b)=plt.subplots(1,2,figsize=(6.48,3.45))
f.subplots_adjust(left=.092,right=.978,bottom=.165,top=.755,wspace=.34)
def plot(ax,j,y):
    return ax.plot(d['rank'],d[y],lw=[1.75,1.55,1.75][j],c=palette[j],linestyle=styles[j],label=labels[j])
style(a,'a   Best error in five checks')
style(b,'b   Change from Screen')
for j,m in enumerate(methods):
    plot(a,j,m)
    if j:
        plot(b,j,m+'_minus_screen')
for ax in (a,b):
    ax.set(xlim=(-3,326),xticks=[1,80,160,240,322],xlabel='Rank among 322 targets')
a.set(ylim=(-.05,3.65),yticks=np.arange(0,3.6,.5),ylabel='Minimum error')
a.axhline(.5,color='#657888',lw=.8,ls='--',zorder=0)
a.text(10,.59,'Pass threshold',fontsize=8,color='#435667')
b.set(ylim=(-1.08,1.25),yticks=[-1,-.5,0,.5,1],ylabel='Paired error difference')
b.axhline(0,color='#435667',lw=.8,zorder=0)
for y,lab in [(.82,'Screen closer'),(-.77,'Mixed list closer')]:
    b.text(163,y,lab,fontsize=8.6,ha='center',color='#435667')
f.legend(*a.get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.51,1.006))
save(f,4)

hist = pd.read_csv('paired/response_bins.csv')
f=plt.figure(figsize=(6.49,5.42))
gs=f.add_gridspec(2,2,left=.087,right=.982,bottom=.114,top=.835,wspace=.30,hspace=.72)
ax=[f.add_subplot(gs[0,:]),f.add_subplot(gs[1,0]),f.add_subplot(gs[1,1])]
for a,s,title,cut,unit in zip(ax,['all','1','8'],
    ['a   Standardized residuals across all responses (1,015 per policy)',
    'b   Reactor outlet (85 targets)','c   Hot outlet (106 targets)'],
    [[-1.25,-.75,-.25,.25,.75,1.25],[-7.5,-2.5,2.5,7.5],[-7.5,-2.5,2.5,7.5]],['Calibration standard deviations','Temperature difference (K)','Temperature difference (K)']):
    style(a,title)
    for j,m in enumerate(methods):
        vals = hist[(hist['system']==s)&(hist.method==m)]['count'].to_numpy()
        a.bar(np.arange(len(vals))+.25*(j-1),vals,.242,color=palette[j],
              edgecolor='white',linewidth=.38,hatch=['','////','..'][j],label=labels[j])
    a.set(xlim=(-.5,len(vals)-.5),ylim=(0,443 if s=='all' else 50),
        xticks=np.arange(-.5,len(vals),1),xlabel=unit,
        ylabel='Responses' if s=='all' else 'Targets')
    a.set_xticklabels(['−∞',*[str(x).replace('-','−') for x in cut],'+∞'])
    a.tick_params(axis='x',labelsize=8.1)
f.legend(*ax[0].get_legend_handles_labels(),loc='upper center',frameon=False,ncol=3,bbox_to_anchor=(.5,.999))
save(f,'S1')

