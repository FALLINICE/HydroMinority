"""HydroMinority Arm A: six-class image classification on original images.
Run from project root. One model and split seed per invocation.
"""
import argparse
import csv
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image, ImageOps
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, f1_score)

MODELS = {
    'resnet50': models.ResNet50_Weights.DEFAULT,
    'efficientnet_b0': models.EfficientNet_B0_Weights.DEFAULT,
    'convnext_tiny': models.ConvNeXt_Tiny_Weights.DEFAULT,
    'vit_b_16': models.ViT_B_16_Weights.DEFAULT,
    'swin_t': models.Swin_T_Weights.DEFAULT,
}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def load_data(coco, images, split):
    with open(coco, encoding='utf-8') as f:
        data = json.load(f)
    cats = {c['id']: c['name'] for c in data['categories']}
    used = sorted({a['category_id'] for a in data['annotations']})
    names = [cats[c] for c in used]
    expected = {f'{crop}-{condition}'.lower() for crop in ('Bayam','Pakcoy','Selada')
                for condition in ('Healthy','Diseased')}
    if {n.strip().lower() for n in names} != expected:
        raise ValueError(f'Unexpected class names: {names}')
    mapping = {c: i for i, c in enumerate(used)}
    counts = defaultdict(Counter)
    for a in data['annotations']:
        if min(a['bbox'][2:]) >= 2:
            counts[a['image_id']][mapping[a['category_id']]] += 1
    by_file = {}
    for im in data['images']:
        name = Path(im['file_name']).name
        if name in by_file:
            raise ValueError(f'Duplicate COCO basename: {name}')
        by_file[name] = counts[im['id']]
    index = defaultdict(list)
    for p in Path(images).rglob('*'):
        if p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp'}:
            index[p.name].append(p)
    parts = defaultdict(list)
    seen = set()
    audit = []
    with open(split, encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            name = Path(row['file']).name
            s = row['split']
            if s not in ('train','valid','test') or name in seen:
                raise ValueError(f'Invalid or duplicate split row: {row}')
            seen.add(name)
            if len(index[name]) != 1:
                raise ValueError(f'Expected exactly one image for {name}; found {index[name]}')
            if not by_file.get(name):
                raise ValueError(f'No usable annotation for {name}')
            ranked = by_file[name].most_common()
            # Match the existing detector: majority box class; ties use COCO annotation order.
            label = ranked[0][0]
            plain = int(row['plain_bg'])
            if plain not in (0,1):
                raise ValueError(f'Invalid plain_bg: {row}')
            parts[s].append((index[name][0], label, plain, name))
            if len(ranked) > 1:
                audit.append({'file': name, 'split': s, 'label': names[label],
                              'tie': len(ranked)>1 and ranked[0][1]==ranked[1][1],
                              'box_counts': {names[k]:v for k,v in ranked}})
    for s in ('train','valid','test'):
        if not parts[s]:
            raise ValueError(f'Empty split: {s}')
    return names, parts, audit


class LeafDataset(Dataset):
    def __init__(self, rows, train=False):
        self.rows = rows
        # Keep the entire scene rather than center-cropping away background.
        ops = [transforms.Resize((224,224), antialias=True)]
        if train:
            ops += [transforms.RandomHorizontalFlip(), transforms.ColorJitter(.2,.2,.2)]
        self.transform = transforms.Compose(ops + [transforms.ToTensor(),
            transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, label, _, _ = self.rows[i]
        with Image.open(path) as im:
            x = self.transform(im.convert('RGB'))
        return x, label


def build_model(name, k):
    m = getattr(models, name)(weights=MODELS[name])
    if name == 'resnet50':
        m.fc = nn.Linear(m.fc.in_features, k)
    elif name in ('efficientnet_b0','convnext_tiny'):
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, k)
    elif name == 'vit_b_16':
        m.heads.head = nn.Linear(m.heads.head.in_features, k)
    elif name == 'swin_t':
        m.head = nn.Linear(m.head.in_features, k)
    return m


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    ys, ps, probs = [], [], []
    for x, y in loader:
        logits = model(x.to(device))
        if not torch.isfinite(logits).all():
            raise RuntimeError('Non-finite evaluation logits')
        p = logits.softmax(1).cpu()
        ys.extend(y.tolist())
        ps.extend(p.argmax(1).tolist())
        probs.extend(p.tolist())
    return np.array(ys), np.array(ps), np.array(probs)


def metrics(y, p, names):
    labels = list(range(len(names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y, p, labels=labels, zero_division=0)
    present = support > 0
    cond = np.array([int(n.lower().endswith('-healthy')) for n in names])
    crops = np.array([n.rsplit('-',1)[0].lower() for n in names])
    per_crop = {}
    for crop in sorted(set(crops)):
        mask = crops[y] == crop
        if mask.any():
            # Wrong crop is an error even if its predicted condition is correct.
            cp = np.where(crops[p[mask]] == crop, cond[p[mask]], -1)
            per_crop[crop] = {'n': int(mask.sum()), 'macro_f1': float(f1_score(
                cond[y[mask]], cp, labels=[0,1], average='macro', zero_division=0))}
    return {'n_images': len(y), 'accuracy': float(accuracy_score(y,p)),
            'macro_precision': float(precision[present].mean()),
            'macro_recall': float(recall[present].mean()),
            'img_macro_f1': float(f1[present].mean()),
            'macro_f1_fixed_six': float(f1.mean()),
            'cond_macro_f1': float(f1_score(cond[y],cond[p],labels=[0,1],average='macro',zero_division=0)),
            'img_f1_per_class': {n: float(f1[i]) if present[i] else None for i,n in enumerate(names)},
            'support': dict(zip(names, support.tolist())),
            'per_crop_condition': per_crop,
            'confusion_matrix': confusion_matrix(y,p,labels=labels).tolist()}


def evaluate(y,p,rows,names):
    plain = np.array([r[2] for r in rows])
    subsets = {'all': np.ones(len(y),dtype=bool),'natural':plain==0,'plain':plain==1}
    return {k:metrics(y[m],p[m],names) for k,m in subsets.items() if m.any()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', choices=MODELS, default='resnet50')
    ap.add_argument('--coco', required=True)
    ap.add_argument('--images', required=True)
    ap.add_argument('--splits-dir', default='data/processed/splits')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--patience', type=int, default=10)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--workers', type=int, default=0)
    ap.add_argument('--amp', action='store_true', help='Opt in to CUDA mixed precision; default FP32')
    ap.add_argument('--smoke', action='store_true', help='Do not evaluate test set')
    a = ap.parse_args()
    seed_everything(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'best.pt').exists():
        raise SystemExit('Output already contains best.pt; choose a fresh --out directory.')
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    names, parts, audit = load_data(a.coco,a.images,Path(a.splits_dir)/f'split_seed{a.seed}.csv')
    config = vars(a) | {'class_names':names,'device':str(dev),'torch_version':torch.__version__,
                        'weights':str(MODELS[a.model]),'image_size':224,'optimizer':'AdamW',
                        'precision':'amp_fp16' if a.amp and dev.type=='cuda' else 'fp32',
                        'gradient_clip_norm':None if a.amp and dev.type=='cuda' else 1.0}
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    (out/'mixed_labels.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print('Device:',dev,'| Model:',a.model,'| Classes:',names,flush=True)
    for s, rows in parts.items():
        print(s,len(rows),{names[k]:v for k,v in Counter(r[1] for r in rows).items()},flush=True)
    print('Mixed-label images:',len(audit),flush=True)
    g = torch.Generator().manual_seed(a.seed)
    loaders = {s:DataLoader(LeafDataset(parts[s],s=='train'),batch_size=a.batch_size,
               shuffle=s=='train',num_workers=a.workers,worker_init_fn=seed_worker,
               generator=g if s=='train' else None,pin_memory=dev.type=='cuda') for s in parts}
    model = build_model(a.model,len(names)).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=a.epochs)
    loss_fn = nn.CrossEntropyLoss()
    amp = a.amp and dev.type=='cuda'
    print('Training precision:', 'AMP FP16' if amp else 'FP32', flush=True)
    scaler = torch.amp.GradScaler('cuda',enabled=amp)
    best, best_ep, bad = -1.,0,0
    with open(out/'log.csv','w',newline='',encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['epoch','train_loss','train_accuracy','valid_natural_macro_f1','valid_all_macro_f1','lr','seconds'])
        for ep in range(1,a.epochs+1):
            model.train(); start=time.time(); total=correct=n=0
            for batch_idx, (x,y) in enumerate(loaders['train'], start=1):
                x,y=x.to(dev),y.to(dev)
                optimizer.zero_grad(set_to_none=True)
                if not torch.isfinite(x).all():
                    raise RuntimeError(f'Non-finite input: epoch {ep}, batch {batch_idx}')
                with torch.autocast(device_type=dev.type,enabled=amp):
                    logits=model(x); loss=loss_fn(logits,y)
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Non-finite training loss: epoch {ep}, batch {batch_idx}, AMP={amp}, finite_logits={bool(torch.isfinite(logits).all())}')
                scaler.scale(loss).backward()
                if not amp:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
                scaler.step(optimizer); scaler.update()
                total+=loss.item()*len(y); correct+=(logits.argmax(1)==y).sum().item(); n+=len(y)
            y,p,_=predict(model,loaders['valid'],dev)
            val=evaluate(y,p,parts['valid'],names)
            if 'natural' not in val: raise ValueError('No natural validation images')
            score=val['natural']['img_macro_f1']; elapsed=time.time()-start
            w.writerow([ep,total/n,correct/n,score,val['all']['img_macro_f1'],optimizer.param_groups[0]['lr'],elapsed]); f.flush()
            print(f'Epoch {ep:02d} | loss {total/n:.4f} | train acc {correct/n:.4f} | valid natural F1 {score:.4f} | {elapsed:.1f}s',flush=True)
            if score>best:
                best,best_ep,bad=score,ep,0
                torch.save(model.state_dict(),out/'best.pt')
            else: bad+=1
            scheduler.step()
            if bad>=a.patience: break
    result={'model':a.model,'seed':a.seed,'class_names':names,'best_epoch':best_ep,
            'valid_natural_macro_f1':best,'parameters':n_params,
            **{f'n_{s}':len(rows) for s,rows in parts.items()}}
    if not a.smoke:
        model.load_state_dict(torch.load(out/'best.pt',map_location=dev,weights_only=True))
        y,p,probs=predict(model,loaders['test'],dev)
        result['test']=evaluate(y,p,parts['test'],names)
        with open(out/'predictions.csv','w',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(['file','plain_bg','true','predicted']+[f'p_{n}' for n in names])
            for row,t,q,pr in zip(parts['test'],y,p,probs): w.writerow([row[3],row[2],names[t],names[q],*pr])
        for s,m in result['test'].items(): print(s,'accuracy',round(m['accuracy'],4),'macro-F1',round(m['img_macro_f1'],4))
    (out/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('Saved:',out,flush=True)


if __name__=='__main__':
    main()