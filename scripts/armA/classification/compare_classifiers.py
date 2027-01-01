"""Read completed classifier runs; rank by validation, never by test performance."""
import argparse
import csv
import json
import math
from pathlib import Path

MODELS = ('resnet50', 'efficientnet_b0', 'convnext_tiny', 'vit_b_16', 'swin_t')
SUBSETS = ('natural', 'all', 'plain')
METRICS = ('accuracy', 'macro_precision', 'macro_recall', 'img_macro_f1',
           'macro_f1_fixed_six', 'cond_macro_f1')

def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8') as f:
        if fields:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader(); w.writerows(rows)

def read_runs(root, seeds=None):
    runs = []
    for path in sorted(Path(root).glob('*/seed*/metrics.json')):
        r = json.loads(path.read_text(encoding='utf-8'))
        if not r.get('test'):
            print('Skipping incomplete/smoke run:', path); continue
        if seeds is not None and r['seed'] not in seeds: continue
        if r['model'] != path.parent.parent.name or path.parent.name != f"seed{r['seed']}":
            raise ValueError(f'Run metadata disagrees with directory: {path}')
        r['_path'] = path.parent
        log = path.parent / 'log.csv'
        if log.exists():
            with log.open(encoding='utf-8-sig', newline='') as f:
                r['_log'] = list(csv.DictReader(f))
        else: r['_log'] = []
        runs.append(r)
    if not runs: raise SystemExit(f'No completed runs found under {root}')
    if any(r['class_names'] != runs[0]['class_names'] for r in runs):
        raise ValueError('Class order differs across runs')
    return runs

def flatten(r):
    row = {k:r.get(k) for k in ('model','seed','best_epoch','valid_natural_macro_f1','parameters','n_train','n_valid','n_test')}
    row['epochs_completed'] = len(r['_log']) or None
    row['epoch_seconds_total'] = sum(float(x['seconds']) for x in r['_log']) if r['_log'] else None
    for s in SUBSETS:
        m = r['test'].get(s,{})
        for k in ('n_images',*METRICS): row[f'{s}_{k}'] = m.get(k)
    for k in ('accuracy','img_macro_f1'):
        a,b = row[f'plain_{k}'],row[f'natural_{k}']
        row[f'plain_minus_natural_{k}'] = a-b if a is not None and b is not None else None
    return row

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='results/runs/armA/classification')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--out',default='results/analysis/armA/classification')
    a=p.parse_args(); out=Path(a.out)
    runs=read_runs(a.root,[a.seed]); rows=sorted(map(flatten,runs),key=lambda r:r['valid_natural_macro_f1'],reverse=True)
    for i,r in enumerate(rows,1): r['validation_rank']=i
    write_csv(out/f'comparison_seed{a.seed}.csv',rows)
    details=[]; crops=[]; matrices=[]
    for r in runs:
        for s,m in r['test'].items():
            base={'model':r['model'],'seed':r['seed'],'subset':s}
            for c in r['class_names']:
                details.append(base|{'class':c,'f1':m['img_f1_per_class'].get(c),'support':m['support'].get(c,0)})
            for crop,v in m.get('per_crop_condition',{}).items(): crops.append(base|{'crop':crop,**v})
            for i,t in enumerate(r['class_names']):
                for j,q in enumerate(r['class_names']): matrices.append(base|{'true':t,'predicted':q,'count':m['confusion_matrix'][i][j]})
    write_csv(out/f'per_class_seed{a.seed}.csv',details)
    write_csv(out/f'per_crop_seed{a.seed}.csv',crops)
    write_csv(out/f'confusion_seed{a.seed}.csv',matrices)
    def fmt(x): return 'n/a' if x is None else f'{x:.4f}'
    print(f"{'Model':20} {'Val F1':>9} {'Natural F1':>12} {'All F1':>9} {'Plain F1':>9}")
    for r in rows: print(f"{r['model']:20} {fmt(r['valid_natural_macro_f1']):>9} {fmt(r['natural_img_macro_f1']):>12} {fmt(r['all_img_macro_f1']):>9} {fmt(r['plain_img_macro_f1']):>9}")
    print('Best by validation:',rows[0]['model'])
    missing=set(MODELS)-{r['model'] for r in rows}
    if missing: print('Missing models:',', '.join(sorted(missing)))
    print('Saved:',out)

if __name__=='__main__': main()