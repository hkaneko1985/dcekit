"""Vector figures, generated solely from the tabulated simulation results."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9.2,'axes.labelsize':9.7,
'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
'axes.edgecolor':'#77848c','xtick.labelsize':9,'ytick.labelsize':9,'text.color':'#142936',
'axes.labelcolor':'#142936','xtick.color':'#324754','ytick.color':'#324754',
'legend.fontsize':9.2,'pdf.fonttype':42})
teal='#007366';rust='#B54A14';navy='#223F68'
out=Path('artwork');out.mkdir(exist_ok=True)
def save(f,j):
    for ext in ('png','pdf'):
        f.savefig(out/f'Figure_{j}.{ext}',dpi=400,facecolor='white',metadata={'Creator':'Matplotlib'})
    plt.close(f)
d=pd.read_csv('quota_summary.csv')
q=d.query("system=='All' and tol==.5 and method=='Pair'")
z=q[q.budget==5]
f,a=plt.subplots(figsize=(6.38,3.38))
f.subplots_adjust(left=.145,right=.96,bottom=.20,top=.86)
a.set_axisbelow(True);a.grid(color='#E0E7EB',axis='y',lw=.55)
a.axhline(0,c='#536774',lw=.85)
x=z.quota.to_numpy()
a.bar(x,z.gain,.52,label='Gained',color=teal)
a.bar(x,-z.loss,.52,label='Lost',color=rust)
a.plot(x,z.gain-z.loss,marker='D',mfc='white',mec=navy,mew=1.4,c=navy,lw=1.6,ms=5.7,label='Net change')
for k,g,l in zip(x,z.gain,z.loss):
    a.text(k,g+1.3,'+'+str(g),ha='center',va='bottom',color=teal,weight='bold')
    a.text(k,-l-1.3,'−'+str(l),ha='center',va='top',color=rust,weight='bold')
a.set(xticks=x,ylim=(-46,30),yticks=np.arange(-40,30,10),ylabel='Targets relative to screening',xlabel='Maximum direct proposals in a list of five')
a.tick_params(length=3)
f.legend(loc='upper center',frameon=False,ncol=3,bbox_to_anchor=(.52,.995))
save(f,1)
f,a=plt.subplots(figsize=(6.32,3.85))
f.subplots_adjust(left=.12,right=.966,top=.968,bottom=.16)
for row in q.itertuples():
    x=row.budget;y=row.quota;v=row.gain-row.loss
    c=teal if v>0 else rust
    shade=np.asarray(mpl.colors.to_rgb(c))
    u=min(abs(v)/25,1)**.72
    col=(1-u)*np.array([.944,.956,.962])+u*shade
    a.add_patch(Rectangle((x-.5,y-.5),1,1,fc=col,ec='white',lw=1.2))
    a.text(x,y,(f'{v:+d}' if v else '0').replace('-','−'),fontsize=9.1,color='white' if u>.69 else '#142633',weight='bold',ha='center',va='center')
a.set(xticks=range(1,11),yticks=range(1,11),xlim=(.5,10.5),ylim=(.5,10.5),xlabel='Maximum simulator checks per target',ylabel='Maximum direct proposals')
a.tick_params(length=2)
a.text(1.0,9.2,'Change in targets met',weight='bold',fontsize=10.2)
a.text(1.0,8.05,'+  More than screening',color=teal)
a.text(1.0,7.05,'−  Fewer than screening',color=rust)
save(f,2)
q=pd.read_csv('paired_draws.csv').query("tol==.5 and method=='Pair' and budget==5")
f,axes=plt.subplots(1,2,figsize=(6.35,4.35))
f.subplots_adjust(left=.21,right=.956,wspace=.19,bottom=.145,top=.91)
titles=['Change in targets met','Checks saved']
keys=['Reactor','Grains','Exchanger','Sorption']
labels=['Reactor','Grain growth','Exchanger','Sorption']
for j,a in enumerate(axes):
    for k,key in enumerate(keys):
        x=q[q.system==key].sort_values('draw')
        if k%2==1:a.axhspan(k*4-.5,k*4+3.5,fc='#eef3f6')
        for m,z in enumerate(x.itertuples()):
            y=4*k+m; v=z.gain-z.loss if not j else z.saved
            c=teal if v>0 else rust if v<0 else '#61727e'
            a.hlines(y,0,v,lw=1.5,color=c)
            a.scatter(v,y,s=23,marker='o' if v>0 else 's' if v<0 else 'D',fc=c,ec='none',zorder=4)
    a.axvline(0,color='#63737a',lw=.7)
    a.set(yticks=range(16),ylim=(15.5,-.5),xticks=[-1,0,1,2,3] if not j else [-5,0,5,10,15],xlim=(-1.45,3.45) if not j else (-8,16))
    a.set_yticklabels([f'{labels[k]} {m+1}' if not j else '' for k in range(4) for m in range(4)],fontsize=8.2)
    a.tick_params(length=2);a.grid(axis='x',lw=.45,color='#D6DFE4');a.set_axisbelow(True)
    a.set_title(('a   ' if not j else 'b   ')+titles[j],fontsize=9.6,weight='bold',loc='left',pad=8)
f.text(.58,.026,'Positive values favor one direct proposal',ha='center',fontsize=9.1)
save(f,3)
