"""Aggregate repeated split seeds with sample SD; report coverage explicitly."""
import argparse
import math
import statistics
from pathlib import Path
from collections import defaultdict
from scripts.armA.classification.compare_classifiers import read_runs, flatten, write_csv, MODELS

def summarize(values):
    v=[float(x) for x in values if x is not None and math.isfinite(float(x))]
    return {'n':len(v),'mean':statistics.mean(v) if v else None,
            'std':statistics.stdev(v) if len(v)>1 else None}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='results/runs/armA/classification')
    p.add_argument('--out',default='results/analysis/armA/classification')
    p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44,45,46])
    a=p.parse_args(); out=Path(a.out); runs=read_runs(a.root,a.seeds)
    groups=defaultdict(list)
    for r in runs: groups[r['model']].append(r)
    summary=[]; per_class=[]; per_crop=[]; coverage=[]; paired=[]
    for model,rs in sorted(groups.items()):
        seeds=sorted(r['seed'] for r in rs)
        coverage.append({'model':model,'completed_seeds':','.join(map(str,seeds)), 'missing_seeds':','.join(map(str,sorted(set(a.seeds)-set(seeds))))})
        flat=list(map(flatten,rs))
        for k in flat[0]:
            if k in ('model','seed'): continue
            summary.append({'model':model,'metric':k,**summarize([r[k] for r in flat])})
        for s in ('natural','all','plain'):
            for c in rs[0]['class_names']:
                ms=[r['test'].get(s,{}) for r in rs]
                per_class.append({'model':model,'subset':s,'class':c,**summarize([m.get('img_f1_per_class',{}).get(c) for m in ms]),'support_mean':summarize([m.get('support',{}).get(c) for m in ms])['mean']})
            for c in ('bayam','pakcoy','selada'):
                per_crop.append({'model':model,'subset':s,'crop':c,**summarize([r['test'].get(s,{}).get('per_crop_condition',{}).get(c,{}).get('macro_f1') for r in rs])})
    for m in sorted(set(MODELS)-set(groups)):
        coverage.append({'model':m,'completed_seeds':'','missing_seeds':','.join(map(str,a.seeds))})
    # Paired differences on matching seeds; descriptive, not independent-sample inference.
    for i,m in enumerate(sorted(groups)):
        for other in sorted(groups)[i+1:]:
            x={r['seed']:r for r in groups[m]}; y={r['seed']:r for r in groups[other]}
            seeds=sorted(x.keys() & y.keys())
            for subset in ('natural','all','plain'):
                for metric in ('accuracy','img_macro_f1'):
                    diffs=[]; used=[]
                    for seed in seeds:
                        u=x[seed]['test'].get(subset,{}).get(metric); v=y[seed]['test'].get(subset,{}).get(metric)
                        if u is not None and v is not None: diffs.append(u-v); used.append(seed)
                    paired.append({'model_a':m,'model_b':other,'subset':subset,'metric':metric,'seeds':','.join(map(str,used)),**summarize(diffs)})
    for name,rows in [('aggregate',summary),('aggregate_per_class',per_class),('aggregate_per_crop',per_crop),('seed_coverage',coverage),('paired_differences',paired)]: write_csv(out/f'{name}.csv',rows)
    for r in coverage: print(r)
    print('Natural test macro-F1 (mean +/- sample SD):')
    for r in summary:
        if r['metric']=='natural_img_macro_f1':
            sd='n/a' if r['std'] is None else f"{r['std']:.4f}"
            print(r['model'],f"{r['mean']:.4f}" if r['mean'] is not None else 'n/a','+/-',sd,'n=',r['n'])
    print('Saved:',out,'\nRepeated splits may overlap; SD is descriptive, not a confidence interval.')

if __name__=='__main__': main()