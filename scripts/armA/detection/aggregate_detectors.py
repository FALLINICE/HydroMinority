"""Descriptive repeated-split summaries and matched-seed comparisons."""
import argparse, statistics as st
from itertools import combinations
from pathlib import Path
from compare_detectors import MODELS,SEEDS,SUBSETS,METRICS,CLASSES,ROOT,OUT,load,extract,write

def stats(values):
    v=[x for x in values if x is not None]
    return dict(n=len(v),mean=st.mean(v) if v else None,std=st.stdev(v) if len(v)>1 else None,min=min(v) if v else None,max=max(v) if v else None)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default=ROOT);p.add_argument('--out',default=OUT);a=p.parse_args();out=Path(a.out)
    summary,classes,gaps,_=extract(load(a.root)); agg=[]; ca=[]; ga=[]; paired=[]; coverage=[]; training=[]
    common=sorted(set.intersection(*(set(SEEDS[m]) for m in MODELS)))
    for m in MODELS:
        coverage.append(dict(model=m,n=len(SEEDS[m]),seeds=';'.join(map(str,SEEDS[m])),omitted='43' if m=='fasterrcnn' else ''))
        for scope,seeds in [('available',SEEDS[m]),('all_models_common',common)]:
            filt=lambda rows:[r for r in rows if r['model']==m and r['seed'] in seeds]
            base=dict(model=m,scope=scope)
            for s in SUBSETS:
                rs=[r for r in filt(summary) if r['subset']==s]
                for k in METRICS:agg.append(dict(**base,subset=s,metric=k,**stats([r[k] for r in rs])))
                for c in CLASSES:
                    rr=[r for r in filt(classes) if r['subset']==s and r['class']==c]
                    for k in ('ap','image_f1','support'):ca.append(dict(**base,subset=s,**{'class':c},metric=k,**stats([r[k] for r in rr])))
            for k in ('natural_common_map','plain_common_map','common_map_gap','raw_map_gap','accuracy_gap','fixed_six_f1_gap'):
                ga.append(dict(**base,metric=k,**stats([r[k] for r in filt(gaps)])))
            rs=[r for r in filt(summary) if r['subset']=='all']
            for k in ('valid_map','best_epoch','epochs_completed','epoch_seconds_total','seconds_per_epoch','parameters','trainable_parameters'):
                training.append(dict(**base,metric=k,**stats([r[k] for r in rs])))
    idx={(r['model'],r['seed'],r['subset']):r for r in summary}
    for m1,m2 in combinations(MODELS,2):
        seeds=sorted(set(SEEDS[m1])&set(SEEDS[m2]))
        for s in SUBSETS:
            for k in METRICS:
                d=[idx[m1,i,s][k]-idx[m2,i,s][k] for i in seeds]
                paired.append(dict(model_a=m1,model_b=m2,subset=s,metric=k,seeds=';'.join(map(str,seeds)),**stats(d)))
    for name,rows in [('aggregate_metrics',agg),('aggregate_per_class',ca),('aggregate_background_gaps',ga),('paired_differences',paired),('coverage',coverage),('aggregate_training',training)]:write(out/(name+'.csv'),rows)
    print('Natural test mAP (available seeds; mean ± sample SD):')
    for r in sorted((r for r in agg if r['scope']=='available' and r['subset']=='natural' and r['metric']=='map'),key=lambda r:-r['mean']):print(f"{r['model']:12} {100*r['mean']:.2f} ± {100*r['std']:.2f}% (n={r['n']})")
    print('Descriptive only: split seeds overlap; no independence-based significance claims.')
if __name__=='__main__':main()
