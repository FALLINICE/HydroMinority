"""Publication figures from existing classifier artifacts (no training)."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.armA.classification.compare_classifiers import read_runs, SUBSETS

def save(fig, out, name):
    fig.tight_layout(); fig.savefig(out/f'{name}.png',dpi=300,bbox_inches='tight'); fig.savefig(out/f'{name}.pdf',bbox_inches='tight'); plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='results/runs/armA/classification')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--out',default='results/analysis/armA/classification/figures')
    a=p.parse_args(); out=Path(a.out)/f'seed{a.seed}'; out.mkdir(parents=True,exist_ok=True)
    runs=sorted(read_runs(a.root,[a.seed]),key=lambda r:r['valid_natural_macro_f1'],reverse=True)
    names=[r['model'] for r in runs]; classes=runs[0]['class_names']; x=np.arange(len(runs))
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    for key,title,yl in [('train_loss','Training loss','Cross-entropy'),('train_accuracy','Training accuracy','Accuracy'),('valid_natural_macro_f1','Natural validation macro-F1','Macro-F1'),('valid_all_macro_f1','Complete validation macro-F1','Macro-F1')]:
        fig,ax=plt.subplots(figsize=(8,4.5))
        for r in runs:
            log=r['_log']
            if not log: continue
            ax.plot([int(v['epoch']) for v in log],[float(v[key]) for v in log],label=r['model'])
            if key=='valid_natural_macro_f1': ax.scatter(r['best_epoch'],r['valid_natural_macro_f1'],s=25)
        ax.set(xlabel='Epoch',ylabel=yl,title=title); ax.legend(fontsize=8); ax.grid(alpha=.2); save(fig,out,key)
    for metric,label in [('accuracy','Accuracy'),('img_macro_f1','Macro-F1 (present classes)'),('macro_f1_fixed_six','Macro-F1 (fixed six classes)')]:
        fig,ax=plt.subplots(figsize=(9,4.8))
        for j,s in enumerate(SUBSETS):
            vals=[r['test'].get(s,{}).get(metric,np.nan) for r in runs]
            ax.bar(x+(j-1)*.25,vals,.24,label=s)
        ax.set_xticks(x,names,rotation=20,ha='right'); ax.set(ylabel=label,ylim=(0,1.08),title=f'Test {label}, seed {a.seed}'); ax.legend(); save(fig,out,metric)
    for s in SUBSETS:
        fig,ax=plt.subplots(figsize=(9,4.5)); arr=np.array([[r['test'].get(s,{}).get('img_f1_per_class',{}).get(c) if r['test'].get(s,{}).get('img_f1_per_class',{}).get(c) is not None else np.nan for c in classes] for r in runs],float)
        im=ax.imshow(arr,vmin=0,vmax=1,cmap='viridis',aspect='auto'); fig.colorbar(im,ax=ax,label='F1')
        ax.set_xticks(range(len(classes)),classes,rotation=35,ha='right'); ax.set_yticks(range(len(names)),names); ax.set_title(f'Per-class F1 and support: {s}')
        for i,r in enumerate(runs):
            for j,c in enumerate(classes):
                v=arr[i,j]; n=r['test'].get(s,{}).get('support',{}).get(c,0)
                ax.text(j,i,('n/a' if np.isnan(v) else f'{v:.2f}')+f'\n(n={n})',ha='center',va='center',fontsize=8,color='white' if np.isfinite(v) and v<.55 else 'black')
        save(fig,out,f'per_class_{s}')
        for r in runs:
            m=r['test'].get(s)
            if not m: continue
            cm=np.array(m['confusion_matrix']); fig,ax=plt.subplots(figsize=(7,6)); im=ax.imshow(cm,cmap='Blues'); fig.colorbar(im,ax=ax)
            ax.set_xticks(range(len(classes)),classes,rotation=45,ha='right'); ax.set_yticks(range(len(classes)),classes); ax.set(xlabel='Predicted',ylabel='Actual',title=f"{r['model']} — {s} (counts)")
            for i in range(len(classes)):
                for j in range(len(classes)): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
            save(fig,out,f"confusion_{r['model']}_{s}")
    fig,ax=plt.subplots(figsize=(8,4.5))
    for r in runs:
        if not r['_log'] or 'natural' not in r['test']: continue
        t=sum(float(v['seconds']) for v in r['_log'])/60; f=r['test']['natural']['img_macro_f1']; ax.scatter(t,f); ax.annotate(r['model'],(t,f),xytext=(4,5),textcoords='offset points',fontsize=8)
    ax.set(xlabel='Logged epoch time (minutes)',ylabel='Natural test macro-F1',title='Training cost vs performance'); ax.set_ylim(0,1.05); save(fig,out,'efficiency')
    # One-vs-rest curves on natural test images; skip classes without both outcomes.
    from sklearn.metrics import roc_curve, precision_recall_curve, auc, average_precision_score
    for r in runs:
        path=r['_path']/'predictions.csv'
        if not path.exists(): print('Missing predictions:',path); continue
        with path.open(encoding='utf-8-sig',newline='') as f: rows=[v for v in csv.DictReader(f) if int(v['plain_bg'])==0]
        if not rows: continue
        for kind in ('roc','pr'):
            fig,ax=plt.subplots(figsize=(7,5))
            for c in classes:
                y=np.array([v['true']==c for v in rows],int); score=np.array([float(v['p_'+c]) for v in rows])
                if len(np.unique(y))<2: continue
                if kind=='roc':
                    xx,yy,_=roc_curve(y,score); label=f'{c} (AUC {auc(xx,yy):.2f})'
                else:
                    yy,xx,_=precision_recall_curve(y,score); label=f'{c} (AP {average_precision_score(y,score):.2f})'
                ax.plot(xx,yy,label=label)
            if kind=='roc': ax.plot([0,1],[0,1],'--',color='gray',linewidth=1)
            ax.set(xlabel='False positive rate' if kind=='roc' else 'Recall',ylabel='True positive rate' if kind=='roc' else 'Precision',title=f"{r['model']} — natural test {kind.upper()}",xlim=(0,1),ylim=(0,1.04)); ax.legend(fontsize=7); save(fig,out,f"{kind}_{r['model']}")
    print('Saved PNG and PDF figures:',out)

if __name__=='__main__': main()