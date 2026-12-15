from pathlib import Path
import numpy as np,sys,csv,os
base=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
os.environ['MPLBACKEND']='Agg'
import matplotlib as mpl
import matplotlib.pyplot as plt
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'font.size':9})
p=Path(__file__).parent
rows1=[r for r in csv.DictReader((base/'02_banking77/accuracy_by_mix.csv').open()) if r['workload']=='primary_75' and r['comparator']=='fixed' and float(r['inside_share']) in (0,.1,.25,.5,.75,1)]
rows2=[r for r in csv.DictReader((base/'03_clinc150/official/traffic.csv').open()) if r['workload']=='primary75' and r['alignment']=='matched' and r['comparator']=='fixed']
fig,axes=plt.subplots(1,2,figsize=(8.0,3.0),sharey=True)
lo=min(float(r['lo']) for r in rows1+rows2);hi=max(float(r['hi']) for r in rows1+rows2)
for i,(ax,rows,title,col) in enumerate(zip(axes,[rows1,rows2],['a   BANKING77','b   CLINC150'],['#305878','#0d756b'])):
    x=np.array([float(r['inside_share' if i==0 else 'share'])*100 for r in rows])
    assert np.array_equal(x,[0,10,25,50,75,100])
    y,l,h=np.array([[float(r[k]) for r in rows] for k in ('difference_pp','lo','hi')])
    ax.set_xlim(-4,104);ax.set_ylim(min(-.1,lo)-.10,max(.1,hi)+.10)
    ax.grid(axis='y',color='#dfe6ea',linewidth=.65);ax.set_axisbelow(True)
    ax.axhline(0,color='#334455',lw=.9);ax.plot(x,y,color=col,lw=1.5)
    ax.errorbar(x,y,yerr=[y-l,h-y],fmt='o',ms=4.8,capsize=3,mew=1,ecolor=col,mec=col,mfc='white',elinewidth=1.05)
    if i:ax.scatter(75,y[4],s=28,c=col,zorder=8)
    ax.set_xticks(x);ax.tick_params(length=0,pad=5,labelsize=8.5,colors='#263947')
    ax.set_title(title,loc='left',fontweight='bold',color='#1b3043',fontsize=10,pad=9)
axes[0].set_ylabel('Accuracy difference (pp)',labelpad=7)
fig.subplots_adjust(left=.096,right=.98,bottom=.23,top=.845,wspace=.115)
fig.text(.53,.043,'In-domain share of subsequent requests (%)',ha='center',fontsize=9)
fig.savefig(p/'traffic_comparison.pdf');fig.savefig(p/'traffic_comparison.png',dpi=166)

