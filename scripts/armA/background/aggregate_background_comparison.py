"""Aggregate matched background comparisons across repeated dataset splits.
Run from the HydroMinority root. No training or source-file modifications.
"""
import argparse
import csv
import json
import math
import statistics as st
from collections import defaultdict
from itertools import combinations
from pathlib import Path

MODELS = ('resnet50','efficientnet_b0','convnext_tiny','vit_b_16','swin_t',
          'background_histogram','majority_prior','background_specific_prior')
SUBSETS = ('all','natural','plain')
METRICS = ('accuracy','macro_precision','macro_recall','macro_f1','fixed_six_macro_f1')
NAMES = dict(zip(MODELS, ('ResNet-50','EfficientNet-B0','ConvNeXt-Tiny','ViT-B/16','Swin-Tiny',
                         'Background histogram','Majority prior','Background-specific prior')))


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    if not rows:
        raise ValueError(f'No rows for {path}')
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def num(value):
    if value is None or str(value).strip().lower() in ('','none','nan','n/a'):
        return None
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f'Non-finite number: {value}')
    return v


def stats(values):
    v = [x for x in values if x is not None]
    return {'n':len(v), 'mean':st.mean(v) if v else None,
            'std':st.stdev(v) if len(v)>1 else None}


def indexed(rows, keys, path):
    result = {}
    for r in rows:
        k = tuple(r[x] for x in keys)
        if k in result:
            raise ValueError(f'Duplicate key {k} in {path}')
        result[k] = r
    return result


def load(root, seeds):
    summaries, classes, coverage = {}, {}, {}
    labels = None
    for seed in seeds:
        folder = root / f'seed{seed}'
        info = json.loads((folder/'comparison_info.json').read_text(encoding='utf-8'))
        if info['seed'] != seed:
            raise ValueError(f'Seed mismatch in {folder}')
        s = indexed(read(folder/'matched_comparison.csv'), ('model','subset'), folder)
        c = indexed(read(folder/'matched_per_class.csv'), ('model','subset','class'), folder)
        v = indexed(read(folder/'test_coverage_per_class.csv'), ('subset','class'), folder)
        current = {k[1] for k in v}
        if len(current)!=6 or (labels is not None and labels!=current):
            raise ValueError(f'Class mismatch in {folder}')
        labels = current
        if set(s)!={(m,b) for m in MODELS for b in SUBSETS}:
            raise ValueError(f'Missing or unexpected model/subset rows in {folder}')
        if set(c)!={(m,b,l) for m in MODELS for b in SUBSETS for l in labels} or set(v)!={(b,l) for b in SUBSETS for l in labels}:
            raise ValueError(f'Incomplete class/coverage rows in {folder}')
        for b in SUBSETS:
            total = sum(int(v[b,l]['total']) for l in labels)
            included = sum(int(v[b,l]['included']) for l in labels)
            for l in labels:
                r=v[b,l]; t,i,e=(int(r[k]) for k in ('total','included','excluded'))
                if min(t,i,e)<0 or t!=i+e:
                    raise ValueError(f'Invalid coverage in {folder}: {b}/{l}')
                for m in MODELS:
                    r=c[m,b,l]
                    if int(r['support'])!=i:
                        raise ValueError(f'Support mismatch: {folder}/{m}/{b}/{l}')
                    for metric in ('precision','recall','f1'):
                        x=num(r[metric])
                        if i and (x is None or not 0<=x<=1):
                            raise ValueError(f'Invalid class metric: {folder}/{m}/{b}/{l}')
            if b=='all' and (total!=info['test_total'] or included!=info['test_eligible']):
                raise ValueError(f'Coverage metadata mismatch in {folder}')
            for m in MODELS:
                if int(s[m,b]['n_images'])!=included:
                    raise ValueError(f'Unmatched evaluation counts in {folder}')
                for metric in METRICS:
                    x=num(s[m,b][metric])
                    if x is None or not 0<=x<=1:
                        raise ValueError(f'Invalid summary metric: {folder}/{m}/{b}/{metric}')
        for l in labels:
            for k in ('total','included','excluded'):
                if int(v['all',l][k])!=int(v['natural',l][k])+int(v['plain',l][k]):
                    raise ValueError(f'Subset coverage mismatch in {folder}/{l}')
        summaries[seed]=s; classes[seed]=c; coverage[seed]=v
    return summaries,classes,coverage,sorted(labels)


def figures(out, summary, gaps, labels, per_class):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    out.mkdir(parents=True,exist_ok=True)
    lookup={(r['model'],r['subset'],r['metric']):r for r in summary}
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(out/f'{name}.png',dpi=300,bbox_inches='tight')
        fig.savefig(out/f'{name}.pdf',bbox_inches='tight')
        plt.close(fig)
    for metric in ('accuracy','macro_f1','fixed_six_macro_f1'):
        fig,ax=plt.subplots(figsize=(11,5.8))
        x=np.arange(len(MODELS)); width=.25
        for j,b in enumerate(SUBSETS):
            rows=[lookup[m,b,metric] for m in MODELS]
            ax.bar(x+(j-1)*width,[100*r['mean'] for r in rows],width,
                   yerr=[100*(r['std'] or 0) for r in rows],capsize=3,label=b)
        ax.set_xticks(x,[NAMES[m] for m in MODELS],rotation=28,ha='right')
        ax.set_ylabel(metric.replace('_',' ').capitalize()+' (%)')
        ax.set_ylim(0,125); ax.legend(); ax.grid(axis='y',alpha=.2)
        ax.set_title('Matched test subsets: mean +/- sample SD')
        save(fig,f'matched_{metric}')
    fig,ax=plt.subplots(figsize=(10,5))
    rows=[r for r in gaps if r['metric']=='accuracy']
    ax.barh([NAMES[r['model']] for r in rows],[100*r['mean'] for r in rows],
            xerr=[100*(r['std'] or 0) for r in rows],capsize=3)
    ax.axvline(0,color='black',lw=.8); ax.invert_yaxis()
    ax.set_xlabel('Plain minus natural accuracy (percentage points)')
    ax.set_title('Within-seed background-associated accuracy differences')
    save(fig,'background_accuracy_gap')
    lookup_c={(r['model'],r['subset'],r['class'],r['metric']):r for r in per_class}
    for subset in SUBSETS:
        fig,ax=plt.subplots(figsize=(10,5.8))
        matrix=np.array([[np.nan if lookup_c[m,subset,l,'f1']['mean'] is None else 100*lookup_c[m,subset,l,'f1']['mean'] for l in labels] for m in MODELS])
        im=ax.imshow(matrix,vmin=0,vmax=100,cmap='viridis',aspect='auto')
        ax.set_xticks(range(len(labels)),labels,rotation=30,ha='right')
        ax.set_yticks(range(len(MODELS)),[NAMES[m] for m in MODELS])
        for i,m in enumerate(MODELS):
            for j,l in enumerate(labels):
                r=lookup_c[m,subset,l,'f1']; val=matrix[i,j]
                ax.text(j,i,'n/a' if np.isnan(val) else f'{val:.1f}\n(n={r["n"]})',ha='center',va='center',fontsize=8,color='white' if np.isnan(val) or val<55 else 'black')
        fig.colorbar(im,ax=ax,label='Mean F1 (%)')
        ax.set_title(f'{subset.capitalize()} matched per-class F1 (n = contributing seeds)')
        save(fig,f'per_class_f1_{subset}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('results/analysis/armA/background_comparison'))
    p.add_argument('--out',type=Path,default=None)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44,45,46])
    p.add_argument('--no-figures',action='store_true')
    a=p.parse_args(); seeds=a.seeds
    if len(set(seeds))!=len(seeds): p.error('Duplicate seeds')
    out=a.out or a.root/'aggregate'
    s,c,v,labels=load(a.root,seeds)
    summary=[]; per_class=[]; cov=[]; pairs=[]; gaps=[]
    for m in MODELS:
        for b in SUBSETS:
            for metric in METRICS:
                summary.append({'model':m,'subset':b,'metric':metric,**stats([num(s[z][m,b][metric]) for z in seeds])})
            for l in labels:
                support=[int(c[z][m,b,l]['support']) for z in seeds]
                for metric in ('precision','recall','f1'):
                    vals=[num(c[z][m,b,l][metric]) if support[i]>0 else None for i,z in enumerate(seeds)]
                    per_class.append({'model':m,'subset':b,'class':l,'metric':metric,**stats(vals),'support_mean':st.mean(support),'support_total':sum(support)})
        for metric in METRICS:
            gaps.append({'model':m,'metric':metric,'difference':'plain_minus_natural',**stats([num(s[z][m,'plain'][metric])-num(s[z][m,'natural'][metric]) for z in seeds])})
    for b in SUBSETS:
        for l in ['__ALL__']+labels:
            counts=[]
            for z in seeds:
                ls=labels if l=='__ALL__' else [l]
                t,i,e=[sum(int(v[z][b,k][field]) for k in ls) for field in ('total','included','excluded')]
                counts.append((t,i,e))
            rates=[i/t if t else None for t,i,e in counts]
            total=sum(t for t,i,e in counts); included=sum(i for t,i,e in counts)
            cov.append({'subset':b,'class':l,'total_evaluations':total,'included_evaluations':included,'excluded_evaluations':total-included,'pooled_coverage':included/total if total else None,**stats(rates)})
    for m1,m2 in combinations(MODELS,2):
        for b in SUBSETS:
            for metric in METRICS:
                diffs=[num(s[z][m1,b][metric])-num(s[z][m2,b][metric]) for z in seeds]
                pairs.append({'model_a':m1,'model_b':m2,'subset':b,'metric':metric,'seeds':','.join(map(str,seeds)),**stats(diffs)})
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('aggregate_matched_comparison',summary),('aggregate_matched_per_class',per_class),('aggregate_coverage',cov),('background_paired_differences',pairs),('background_gap_summary',gaps)]:
        write(out/f'{name}.csv',rows)
    (out/'aggregation_info.json').write_text(json.dumps({'seeds':seeds,'source':str(a.root),'std':'sample (ddof=1)','macro_f1':'classes present in ground truth','fixed_six_macro_f1':'all six classes, absent classes score zero','per_class':'absent ground-truth classes excluded from mean and SD','coverage':'pooled counts are repeated evaluations, not unique images','paired_differences':'A minus B, within seed; descriptive only'},indent=2),encoding='utf-8')
    print('Matched macro-F1 (mean +/- sample SD, percent)')
    for m in MODELS:
        vals=[]
        for b in SUBSETS:
            r=next(r for r in summary if (r['model'],r['subset'],r['metric'])==(m,b,'macro_f1'))
            vals.append(f'{100*r["mean"]:.2f} +/- '+(f'{100*r["std"]:.2f}' if r['std'] is not None else 'n/a'))
        print(f'{m:27} all={vals[0]} | natural={vals[1]} | plain={vals[2]}')
    if not a.no_figures: figures(out/'figures',summary,gaps,labels,per_class)
    print(f'Saved: {out}')
    print('Repeated splits may overlap; SD is descriptive, not a confidence interval.')
    print('Matched subsets only; background differences are not causal evidence.')

if __name__=='__main__':
    main()
