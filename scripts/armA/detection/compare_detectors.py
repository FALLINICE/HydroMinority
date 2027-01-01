"""Extract Arm A detector metrics without modifying training outputs."""
import argparse, csv, json, math
from pathlib import Path
MODELS=('fasterrcnn','retinanet','fcos','rtdetr')
SEEDS={m:tuple(s for s in range(42,47) if not(m=='fasterrcnn' and s==43)) for m in MODELS}
SUBSETS=('all','natural','plain')
METRICS=('map','map_50','map_75','mar_100','accuracy','img_macro_f1','macro_f1_fixed_six','macro_precision','macro_recall','cond_macro_f1','no_detection_count')
CLASSES=tuple(f'{c}-{s}' for c in ('Bayam','Pakcoy','Selada') for s in ('Diseased','Healthy'))
ROOT='results/runs/armA/detection'; OUT='results/analysis/armA/detection'
def write(path,rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if not rows: raise ValueError(f'No rows: {path}')
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def number(x,nullable=False):
    if x is None and nullable:return None
    if not isinstance(x,(int,float)) or not math.isfinite(x):raise ValueError(f'Invalid value: {x}')
    return x
def load(root):
    runs=[]; reference={}
    for m in MODELS:
        for seed in SEEDS[m]:
            p=Path(root)/m/f'seed{seed}'/'metrics.json'
            r=json.loads(p.read_text(encoding='utf-8-sig'))
            if (r['model'],r['seed'])!=(m,seed) or r['smoke'] or tuple(r['class_names'])!=CLASSES:raise ValueError(f'Invalid metadata: {p}')
            if r['selection_metric']!='natural_valid_map' or not 1<=r['best_epoch']<=r['epochs_completed']<=r['epochs']:raise ValueError(f'Invalid training metadata: {p}')
            for sub in SUBSETS:
                t=r['test'][sub]
                for k in METRICS:number(t[k])
                for c in CLASSES:
                    number(t['ap_per_class'][c],True);number(t['img_f1_per_class'][c],True);number(t['support'][c])
                if sum(t['support'].values())!=t['n_images']:raise ValueError(f'Support mismatch: {p} {sub}')
                signature=(t['n_images'],t['support'])
                if reference.setdefault((seed,sub),signature)!=signature:raise ValueError(f'Inconsistent test support: {p} {sub}')
            if r['test']['all']['n_images']!=r['split_sizes']['test']:raise ValueError(f'Test size mismatch: {p}')
            if r['test']['all']['n_images']!=sum(r['test'][s]['n_images'] for s in ('natural','plain')):raise ValueError(f'Subset size mismatch: {p}')
            for c in CLASSES:
                if r['test']['all']['support'][c]!=sum(r['test'][s]['support'][c] for s in ('natural','plain')):raise ValueError(f'Subset support mismatch: {p}')
            r['_dir']=p.parent; runs.append(r)
    return runs
def extract(runs):
    summary=[]; classes=[]; gaps=[]; curves=[]
    for r in runs:
        base={'model':r['model'],'seed':r['seed']}
        for s in SUBSETS:
            t=r['test'][s]
            summary.append({**base,'subset':s,'n_images':t['n_images'],**{k:t[k] for k in METRICS},'supported_ap_classes':sum(t['ap_per_class'][c] is not None for c in CLASSES),'valid_map':r['valid_map'],'best_epoch':r['best_epoch'],'epochs_completed':r['epochs_completed'],'epoch_seconds_total':r['epoch_seconds_total'],'seconds_per_epoch':r['epoch_seconds_total']/r['epochs_completed'],'parameters':r['parameters'],'trainable_parameters':r['trainable_parameters']})
            for c in CLASSES:classes.append({**base,'subset':s,'class':c,'support':t['support'][c],'ap':t['ap_per_class'][c],'image_f1':t['img_f1_per_class'][c]})
        n,p=(r['test'][s] for s in ('natural','plain'))
        common=[c for c in CLASSES if all(t['ap_per_class'][c] is not None for t in (n,p))]
        if not common:raise ValueError(f'No common classes: {base}')
        na=sum(n['ap_per_class'][c] for c in common)/len(common);pa=sum(p['ap_per_class'][c] for c in common)/len(common)
        gaps.append({**base,'common_classes':';'.join(common),'n_common_classes':len(common),'natural_common_map':na,'plain_common_map':pa,'common_map_gap':pa-na,'raw_map_gap':p['map']-n['map'],'accuracy_gap':p['accuracy']-n['accuracy'],'fixed_six_f1_gap':p['macro_f1_fixed_six']-n['macro_f1_fixed_six']})
        log=r['_dir']/'log.csv'
        if log.exists():
            with log.open(encoding='utf-8-sig',newline='') as f:
                for row in csv.DictReader(f):curves.append({**base,**{k:float(row[k]) for k in ('epoch','train_loss','valid_map','seconds','peak_reserved_mib')}})
        else:print(f'WARNING: missing convergence log {log}')
    return summary,classes,gaps,curves
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default=ROOT);p.add_argument('--out',default=OUT);a=p.parse_args()
    runs=load(a.root)
    for name,rows in zip(('per_seed','per_class','background_gaps','convergence'),extract(runs)):
        if rows:write(Path(a.out)/(name+'.csv'),rows)
    print(f'Validated {len(runs)} runs; saved CSVs to {a.out}')
if __name__=='__main__':main()
