"""Generate PNG/PDF figures from extracted and aggregated CSVs."""
import argparse,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from compare_detectors import MODELS,CLASSES,OUT
NAMES=['Faster R-CNN','RetinaNet','FCOS','RT-DETR']
def read(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',default=OUT);a=p.parse_args();out=Path(a.out);figdir=out/'figures';figdir.mkdir(parents=True,exist_ok=True)
    agg=read(out/'aggregate_metrics.csv'); gap=read(out/'aggregate_background_gaps.csv'); pc=read(out/'aggregate_per_class.csv'); train=read(out/'aggregate_training.csv')
    def save(fig,name):
        fig.tight_layout();fig.savefig(figdir/(name+'.png'),dpi=300);fig.savefig(figdir/(name+'.pdf'));plt.close(fig)
    def lookup(rows,m,k,**kw):
        r=next(r for r in rows if r['model']==m and r['metric']==k and r['scope']=='available' and all(r[x]==v for x,v in kw.items()));return float(r['mean']),float(r['std'] or 0)
    x=np.arange(4)
    for metric in ('map','map_50','map_75','img_macro_f1','cond_macro_f1'):
        fig,ax=plt.subplots(figsize=(8,4.6));
        for i,s in enumerate(('all','natural','plain')):
            v,e=np.array([lookup(agg,m,metric,subset=s) for m in MODELS]).T*100
            ax.bar(x+(i-1)*.25,v,.24,yerr=e,capsize=3,label=s)
        ax.set_xticks(x,NAMES);ax.set_ylabel(metric+' (%)');ax.legend();ax.set_ylim(0,110);ax.set_title('Mean ± sample SD across available seeds (4/5/5/5)');save(fig,metric+'_by_background')
    fig,ax=plt.subplots(figsize=(8,4.6))
    for i,k in enumerate(('raw_map_gap','common_map_gap')):
        v,e=np.array([lookup(gap,m,k) for m in MODELS]).T*100;ax.bar(x+(i-.5)*.32,v,.3,yerr=e,capsize=3,label=k)
    ax.axhline(0,color='black',lw=.7);ax.set_xticks(x,NAMES);ax.set_ylabel('Plain − natural (percentage points)');ax.legend();save(fig,'background_map_gaps')
    fig,ax=plt.subplots(figsize=(9,4));z=np.array([[lookup(pc,m,'ap',subset='natural',**{'class':c})[0]*100 for c in CLASSES] for m in MODELS]);im=ax.imshow(z,vmin=0,vmax=100,aspect='auto');ax.set_xticks(range(6),CLASSES,rotation=30,ha='right');ax.set_yticks(x,NAMES)
    for i in range(4):
        for j in range(6):ax.text(j,i,f'{z[i,j]:.1f}',ha='center',va='center',color='white' if z[i,j]<50 else 'black')
    fig.colorbar(im,ax=ax,label='AP (%)');save(fig,'natural_class_ap')
    fig,ax=plt.subplots(figsize=(8,4));v,e=np.array([lookup(train,m,'seconds_per_epoch') for m in MODELS]).T/60;ax.bar(x,v,yerr=e,capsize=3);ax.set_xticks(x,NAMES);ax.set_ylabel('Minutes per epoch');save(fig,'epoch_duration')
    if (out/'convergence.csv').exists():
        rows=read(out/'convergence.csv');fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True)
        for m,name,ax in zip(MODELS,NAMES,axes.flat):
            for seed in sorted({r['seed'] for r in rows if r['model']==m}):
                rs=sorted((r for r in rows if r['model']==m and r['seed']==seed),key=lambda r:float(r['epoch']));ax.plot([float(r['epoch']) for r in rs],[100*float(r['valid_map']) for r in rs],label=seed)
            ax.set_title(name);ax.set_xlabel('Epoch');ax.set_ylabel('Natural validation mAP (%)');ax.legend(fontsize=8)
        save(fig,'validation_convergence')
    print(f'Figures saved to {figdir}')
if __name__=='__main__':main()
