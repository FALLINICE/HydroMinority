"""Compare saved classifiers and background probe on identical eligible test images.
No model training. Run from HydroMinority root. Majority priors use training only.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix

MODELS = ('resnet50', 'efficientnet_b0', 'convnext_tiny', 'vit_b_16', 'swin_t')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def index(rows, path):
    result = {}
    for r in rows:
        name = Path(r['file']).name
        if name in result:
            raise ValueError(f'Duplicate filename {name} in {path}')
        result[name] = r
    return result


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--classifiers', type=Path, default=Path('results/runs/armA/classification'))
    p.add_argument('--background', type=Path, default=Path('results/runs/armA/background_only'))
    p.add_argument('--out', type=Path, default=Path('results/analysis/armA/background_comparison'))
    a = p.parse_args()
    seed = f'seed{a.seed}'
    bg = a.background / seed
    out = a.out / seed
    info = json.loads((bg / 'metrics.json').read_text(encoding='utf-8'))
    if info['seed'] != a.seed:
        raise ValueError('Background seed mismatch')
    labels = info['class_names']
    if len(labels) != 6 or len(set(labels)) != 6:
        raise ValueError(f'Expected six unique classes, got {labels}')
    coverage = read_csv(bg / 'coverage.csv')
    cov = index(coverage, 'coverage.csv')
    def included(r):
        v = r['included'].strip().lower()
        if v not in ('true','false','1','0'):
            raise ValueError(f'Invalid included flag: {v}')
        return v in ('true','1')
    for r in coverage:
        if r['class'] not in labels or r['plain_bg'] not in ('0','1') or r['split'] not in ('train','valid','test'):
            raise ValueError(f'Invalid coverage row: {r}')
    all_test = {k:r for k,r in cov.items() if r['split']=='test'}
    eligible = {k:r for k,r in all_test.items() if included(r)}
    if not eligible:
        raise ValueError('No eligible test images')
    train = [r for r in coverage if r['split']=='train' and included(r)]
    if not train:
        raise ValueError('No eligible training images')
    def majority(rows):
        if not rows:
            raise ValueError('No training support for background-specific prior')
        counts = Counter(r['class'] for r in rows)
        return max(labels, key=lambda k: counts[k])
    prior = {b:majority([r for r in train if r['plain_bg']==b]) for b in ('0','1')}
    # The additional prior is told the background type; it is an explicit diagnostic,
    # not a blind image classifier. The global prior is loaded from saved predictions.
    predictions = {}
    for model in MODELS + ('background_histogram','majority_prior'):
        if model in MODELS:
            folder = a.classifiers / model / seed
            m = json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
            if m['seed'] != a.seed or m['model'] != model or set(m['class_names']) != set(labels) or 'test' not in m:
                raise ValueError(f'Incompatible or incomplete run: {folder}')
            path = folder/'predictions.csv'
            rows = read_csv(path)
            expected = all_test
        else:
            path = bg/f'{model}_predictions.csv'
            rows = [r for r in read_csv(path) if r['split']=='test']
            expected = eligible
        table = index(rows, path)
        if set(table) != set(expected):
            missing = sorted(set(expected)-set(table)); extra = sorted(set(table)-set(expected))
            raise ValueError(f'{model}: missing={len(missing)} {missing[:3]}, extra={len(extra)} {extra[:3]}')
        for k,r in table.items():
            if r['true'] != expected[k]['class'] or r['plain_bg'] != expected[k]['plain_bg'] or r['predicted'] not in labels:
                raise ValueError(f'{model}: label/background mismatch or invalid prediction for {k}')
        predictions[model] = {k:table[k]['predicted'] for k in eligible}
    predictions['background_specific_prior'] = {k:prior[r['plain_bg']] for k,r in eligible.items()}
    summary=[]; per_class=[]; matrices=[]; matched=[]; coverage_rows=[]
    for k,r in sorted(eligible.items()):
        matched.append({'file':k,'plain_bg':r['plain_bg'],'true':r['class'],**{m:t[k] for m,t in predictions.items()}})
    for subset, flag in [('all',None),('natural','0'),('plain','1')]:
        ids = sorted(k for k,r in eligible.items() if flag is None or r['plain_bg']==flag)
        full = [r for r in all_test.values() if flag is None or r['plain_bg']==flag]
        for label in labels:
            total=sum(r['class']==label for r in full)
            n=sum(eligible[k]['class']==label for k in ids)
            coverage_rows.append({'subset':subset,'class':label,'total':total,'included':n,'excluded':total-n})
        if not ids:
            continue
        y = [eligible[k]['class'] for k in ids]
        for model, pred in predictions.items():
            q = [pred[k] for k in ids]
            pr,re,f1,support = precision_recall_fscore_support(y,q,labels=labels,average=None,zero_division=0)
            present = support>0
            result={'model':model,'subset':subset,'n_images':len(ids),'accuracy':float(accuracy_score(y,q)), 'macro_precision':float(pr[present].mean()),'macro_recall':float(re[present].mean()),'macro_f1':float(f1[present].mean()),'fixed_six_macro_f1':float(f1.mean())}
            summary.append(result)
            print(f'{subset:8} {model:27} n={len(ids):3} acc={result["accuracy"]:.4f} F1={result["macro_f1"]:.4f}')
            for i,label in enumerate(labels):
                per_class.append({'model':model,'subset':subset,'class':label,'support':int(support[i]),'precision':float(pr[i]) if present[i] else None,'recall':float(re[i]) if present[i] else None,'f1':float(f1[i]) if present[i] else None})
            cm=confusion_matrix(y,q,labels=labels)
            for i,t in enumerate(labels):
                for j,z in enumerate(labels):
                    matrices.append({'model':model,'subset':subset,'true':t,'predicted':z,'count':int(cm[i,j])})
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('matched_comparison',summary),('matched_per_class',per_class),('matched_confusion',matrices),('matched_predictions',matched),('test_coverage_per_class',coverage_rows)]:
        write_csv(out/f'{name}.csv',rows)
    (out/'comparison_info.json').write_text(json.dumps({'seed':a.seed,'test_total':len(all_test),'test_eligible':len(eligible),'background_specific_training_prior':prior,'prior_training_scope':'eligible training images only','classifier_source':str(a.classifiers),'background_source':str(a.background),'macro_f1_definition':'mean over classes present in subset ground truth'},indent=2),encoding='utf-8')
    print(f'Matched {len(eligible)} / {len(all_test)} test images. Saved: {out}')
    print('Subset-specific prior receives the background flag; no test labels used to fit priors.')
    print('Results describe the eligible subset only; not causal evidence of model reliance.')


if __name__=='__main__':
    main()