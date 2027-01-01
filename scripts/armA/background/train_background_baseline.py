"""Background-only probe: RGB histograms outside expanded annotated leaf boxes.
No mask geometry or filename/label/background flag is passed as a feature.
Uses training split only for fitting; validation and test are evaluated separately.
Boxes are imperfect foreground proxies, so this is not a causal shortcut test.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load(coco, images, split):
    d=json.loads(Path(coco).read_text(encoding='utf-8')); cat={c['id']:c['name'] for c in d['categories']}; used=sorted({a['category_id'] for a in d['annotations']}); names=[cat[c] for c in used]; mapping={c:i for i,c in enumerate(used)}
    if {n.lower() for n in names}!={f'{c}-{s}' for c in ('bayam','pakcoy','selada') for s in ('healthy','diseased')}: raise ValueError(f'Unexpected classes: {names}')
    anns=defaultdict(list)
    for a in d['annotations']:
        if min(a['bbox'][2:])>=2: anns[a['image_id']].append((a['bbox'],mapping[a['category_id']]))
    by_name={}
    for im in d['images']:
        n=Path(im['file_name']).name
        if n in by_name: raise ValueError(f'Duplicate COCO basename: {n}')
        by_name[n]=im
    index=defaultdict(list)
    for p in Path(images).rglob('*'):
        if p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp'}: index[p.name].append(p)
    rows=[]; seen=set()
    with Path(split).open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            n=Path(r['file']).name; s=r['split']; plain=int(r['plain_bg'])
            if n in seen or s not in ('train','valid','test') or plain not in (0,1): raise ValueError(f'Invalid split row: {r}')
            seen.add(n)
            if len(index[n])!=1 or n not in by_name: raise ValueError(f'Missing or ambiguous image: {n}')
            im=by_name[n]; boxes=anns[im['id']]
            if not boxes: raise ValueError(f'No usable boxes: {n}')
            label=Counter(k for _,k in boxes).most_common(1)[0][0]
            rows.append({'file':n,'path':index[n][0],'split':s,'plain_bg':plain,'label':label,'boxes':[b for b,_ in boxes],'width':im.get('width'),'height':im.get('height')})
    return names,rows


def features(row,bins,pad,min_pixels):
    with Image.open(row['path']) as im: 
        arr=np.asarray(ImageOps.exif_transpose(im).convert('RGB'))
    h,w=arr.shape[:2]
    if (row['width'] is not None and row['width']!=w) or (row['height'] is not None and row['height']!=h): raise ValueError(f"COCO/image dimensions disagree: {row['file']}")
    keep=np.ones((h,w),bool)
    for x,y,bw,bh in row['boxes']:
        x0=max(0,min(w,math.floor(x-pad*bw))); x1=max(0,min(w,math.ceil(x+bw+pad*bw)))
        y0=max(0,min(h,math.floor(y-pad*bh))); y1=max(0,min(h,math.ceil(y+bh+pad*bh)))
        if x0>=x1 or y0>=y1: raise ValueError(f"Box outside image: {row['file']}")
        keep[y0:y1,x0:x1]=False
    pix=arr[keep]; n=len(pix)
    if n<min_pixels: return None,n,n/(h*w)
    # Normalize each channel histogram by its pixel count; no box area/count or mask pixels.
    hist=np.concatenate([np.histogram(pix[:,c],bins=bins,range=(0,256))[0]/n for c in range(3)])
    return hist,n,n/(h*w)


def metrics(y,p,names):
    labels=list(range(len(names))); precision,recall,f1,support=precision_recall_fscore_support(y,p,labels=labels,average=None,zero_division=0); present=support>0
    cond=np.array([int(n.lower().endswith('-healthy')) for n in names]); crops=np.array([n.rsplit('-',1)[0].lower() for n in names]); per_crop={}
    for c in sorted(set(crops)):
        mask=crops[y]==c
        if mask.any(): per_crop[c]={'n':int(mask.sum()),'macro_f1':float(f1_score(cond[y[mask]],np.where(crops[p[mask]]==c,cond[p[mask]],-1),labels=[0,1],average='macro',zero_division=0))}
    return {'n_images':len(y),'accuracy':float(accuracy_score(y,p)),'macro_precision':float(precision[present].mean()),'macro_recall':float(recall[present].mean()),'img_macro_f1':float(f1[present].mean()),'macro_f1_fixed_six':float(f1.mean()),'cond_macro_f1':float(f1_score(cond[y],cond[p],labels=[0,1],average='macro',zero_division=0)),'img_f1_per_class':{n:float(f1[i]) if present[i] else None for i,n in enumerate(names)},'support':dict(zip(names,support.tolist())),'per_crop_condition':per_crop,'confusion_matrix':confusion_matrix(y,p,labels=labels).tolist()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--coco',default='data/processed/clean/unique_all.coco.json'); p.add_argument('--images',default='data/raw/roboflow_export'); p.add_argument('--splits-dir',default='data/processed/splits'); p.add_argument('--seed',type=int,default=42); p.add_argument('--out',default=None); p.add_argument('--bins',type=int,default=16); p.add_argument('--pad',type=float,default=.05); p.add_argument('--min-pixels',type=int,default=64)
    a=p.parse_args(); out=Path(a.out or f'results/runs/armA/background_only/seed{a.seed}'); out.mkdir(parents=True,exist_ok=True)
    if a.bins<2 or a.pad<0 or a.min_pixels<1: p.error('Invalid feature settings')
    names,rows=load(a.coco,a.images,Path(a.splits_dir)/f'split_seed{a.seed}.csv'); xs=[]; good=[]; audit=[]
    for r in rows:
        v,n,fraction=features(r,a.bins,a.pad,a.min_pixels)
        audit.append({'file':r['file'],'split':r['split'],'plain_bg':r['plain_bg'],'class':names[r['label']],'usable_pixels':n,'background_fraction':fraction,'included':v is not None})
        if v is not None: xs.append(v); good.append(r)
    with (out/'coverage.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(audit[0])); w.writeheader(); w.writerows(audit)
    X=np.asarray(xs); y=np.array([r['label'] for r in good],int); split=np.array([r['split'] for r in good]); plain=np.array([r['plain_bg'] for r in good]); train=split=='train'
    if len(np.unique(y[train]))!=len(names): raise ValueError('Some training classes have no usable background pixels; inspect coverage.csv')
    estimators={'background_histogram':make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=2000,random_state=a.seed)), 'majority_prior':DummyClassifier(strategy='most_frequent')}
    result={'seed':a.seed,'class_names':names,'config':vars(a),'models':{},'coverage':{}}
    for s in ('train','valid','test'):
        for bg in ('all','natural','plain'):
            subset=[r for r in audit if r['split']==s and (bg=='all' or r['plain_bg']==int(bg=='plain'))]; result['coverage'][f'{s}_{bg}']={'total':len(subset),'included':sum(r['included'] for r in subset)}
    for name,est in estimators.items():
        est.fit(X[train],y[train]); reports={}; predrows=[]
        for s in ('valid','test'):
            reports[s]={}
            mask=split==s
            if not mask.any(): continue
            ids=np.flatnonzero(mask); pred=est.predict(X[ids]); probs=est.predict_proba(X[ids])
            for bg in ('all','natural','plain'):
                m=np.ones(len(ids),bool) if bg=='all' else plain[ids]==int(bg=='plain')
                if m.any(): reports[s][bg]=metrics(y[ids][m],pred[m],names)
            for idx,q,pr in zip(ids,pred,probs): predrows.append([good[idx]['file'],s,plain[idx],names[y[idx]],names[q],*pr])
        result['models'][name]=reports
        with (out/f'{name}_predictions.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(['file','split','plain_bg','true','predicted']+['p_'+n for n in names]); w.writerows(predrows)
        for bg,m in reports.get('test',{}).items(): print(name,bg,'n=',m['n_images'],'accuracy=',round(m['accuracy'],4),'macro-F1=',round(m['img_macro_f1'],4))
    (out/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); print('Coverage:',result['coverage']); print('Saved:',out)
    print('Compare on matching included images using prediction files; boxes may leave foreground outside them. No causal claim from this probe alone.')

if __name__=='__main__': main()