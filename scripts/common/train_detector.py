"""HydroMinority: reusable Torchvision detector training, run from project root.
One run per architecture and split seed. Smoke mode never evaluates test data.
RT-DETR is intentionally not implemented here (separate backend needed).
"""
import argparse
import csv
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from torchvision.models import detection as D
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.retinanet import RetinaNetClassificationHead
from torchvision.models.detection.fcos import FCOSClassificationHead
from torchvision.transforms import ColorJitter
from torchvision.transforms import functional as TF

MODELS = ('fasterrcnn', 'retinanet', 'fcos')
PARTS = ('train', 'valid', 'test')


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(_):
    s = torch.initial_seed() % (2**32)
    random.seed(s)
    np.random.seed(s)


def load_data(coco, images, split):
    data = json.loads(Path(coco).read_text(encoding='utf-8-sig'))
    cats = {c['id']: c['name'] for c in data['categories']}
    ids = sorted({a['category_id'] for a in data['annotations']})
    names = [cats[i] for i in ids]
    expected = {f'{c}-{s}' for c in ('bayam', 'pakcoy', 'selada') for s in ('healthy', 'diseased')}
    if len(names) != 6 or {n.lower() for n in names} != expected:
        raise ValueError(f'Unexpected classes: {names}')
    mapping = {c: i for i, c in enumerate(ids)}  # canonical 0..5
    anns = defaultdict(list)
    for a in data['annotations']:
        x, y, w, h = map(float, a['bbox'])
        if not all(math.isfinite(v) for v in (x,y,w,h)):
            raise ValueError(f'Nonfinite bbox: {a}')
        if w < 2 or h < 2:
            continue  # same usable-box rule as classifier
        if a.get('iscrowd', 0):
            raise ValueError('Crowd annotations require explicit handling before training')
        anns[a['image_id']].append(([x,y,x+w,y+h], mapping[a['category_id']]))
    meta = {}
    for im in data['images']:
        n = Path(im['file_name']).name
        if n in meta:
            raise ValueError(f'Duplicate COCO basename: {n}')
        meta[n] = im
    index = defaultdict(list)
    for p in Path(images).rglob('*'):
        if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp'}:
            index[p.name].append(p)
    parts = defaultdict(list)
    seen = set()
    with open(split, encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            n = Path(row['file']).name
            part, plain = row['split'], int(row['plain_bg'])
            if n in seen or part not in PARTS or plain not in (0,1):
                raise ValueError(f'Invalid split row: {row}')
            seen.add(n)
            if n not in meta or len(index[n]) != 1:
                raise ValueError(f'Missing or ambiguous image: {n}')
            im = meta[n]
            objects = anns[im['id']]
            if not objects:
                raise ValueError(f'No usable boxes: {n}')
            parts[part].append(dict(file=n, path=index[n][0], plain=plain,
                size=(int(im['width']),int(im['height'])), objects=objects))
    for part in PARTS:
        if not parts[part]:
            raise ValueError(f'Empty split: {part}')
    return names, parts


class LeafDataset(torch.utils.data.Dataset):
    def __init__(self, rows, train=False):
        self.rows, self.train = rows, train
        self.jitter = ColorJitter(.2,.2,.2)

    def __len__(self):
        return len(self.rows)

    def target(self, i):
        row = self.rows[i]

        boxes = torch.tensor(
            [b for b, l in row['objects']],
            dtype=torch.float32
        )

        labels = torch.tensor(
            [l for b, l in row['objects']],
            dtype=torch.int64
        )

        w, h = row['size']

        # Match the original COCO audit tolerance.
        tolerance = 1.0

        if not torch.isfinite(boxes).all():
            raise ValueError(
                f'Non-finite bbox: {row["file"]}'
            )

        invalid = (
            (boxes[:, 0] < -tolerance) |
            (boxes[:, 1] < -tolerance) |
            (boxes[:, 2] > w + tolerance) |
            (boxes[:, 3] > h + tolerance)
        )

        if invalid.any():
            raise ValueError(
                f'Out-of-bounds bbox: {row["file"]}\n'
                f'Image dimensions: {w} x {h}\n'
                f'Invalid boxes: {boxes[invalid].tolist()}'
            )

        # Clip minor annotation rounding discrepancies.
        boxes[:, 0::2].clamp_(0, w)
        boxes[:, 1::2].clamp_(0, h)

        # Reject invalid boxes after clipping.
        if (boxes[:, 2:] <= boxes[:, :2]).any():
            raise ValueError(
                f'Degenerate bbox: {row["file"]}'
            )

        return {
            'boxes': boxes,
            'labels': labels
        }

    def __getitem__(self, i):
        row = self.rows[i]
        with Image.open(row['path']) as raw:
            img = ImageOps.exif_transpose(raw).convert('RGB')
        if img.size != row['size']:
            raise ValueError(f'Image/COCO dimensions disagree: {row["file"]}: {img.size} vs {row["size"]}')
        t = self.target(i)
        if self.train:
            if random.random() < .5:
                img = TF.hflip(img)
                t['boxes'][:,[0,2]] = img.width - t['boxes'][:,[2,0]]
            img = self.jitter(img)
        return TF.to_tensor(img), t


def collate(batch):
    return tuple(zip(*batch))


def build_model(name, k, min_size, max_size):
    kw = dict(min_size=min_size, max_size=max_size, detections_per_img=100)
    if name == 'fasterrcnn':
        # V1 for a common ResNet-50 FPN backbone family; foreground IDs 1..6.
        m = D.fasterrcnn_resnet50_fpn(weights=D.FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
                                      box_score_thresh=.001, **{k:v for k,v in kw.items() if k!='detections_per_img'},
                                      box_detections_per_img=100)
        m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features,k+1)
    elif name == 'retinanet':
        m = D.retinanet_resnet50_fpn(weights=D.RetinaNet_ResNet50_FPN_Weights.DEFAULT,
                                    score_thresh=.001, **kw)
        m.head.classification_head = RetinaNetClassificationHead(m.backbone.out_channels,
                                      m.anchor_generator.num_anchors_per_location()[0], k)
    elif name == 'fcos':
        m = D.fcos_resnet50_fpn(weights=D.FCOS_ResNet50_FPN_Weights.DEFAULT,
                               score_thresh=.001, **kw)
        m.head.classification_head = FCOSClassificationHead(m.backbone.out_channels,
                                      m.anchor_generator.num_anchors_per_location()[0], k)
    else:
        raise ValueError(name)
    return m


def device_targets(targets, device, model_name):
    return [{'boxes':t['boxes'].to(device),
             'labels':t['labels'].to(device) + int(model_name=='fasterrcnn')} for t in targets]


@torch.inference_mode()
def predict(model, loader, device, model_name):
    model.eval()
    preds, targets = [], []
    for imgs, tgts in loader:
        for p in model([i.to(device) for i in imgs]):
            p = {k:p[k].detach().cpu() for k in ('boxes','scores','labels')}
            p['labels'] -= int(model_name=='fasterrcnn')
            if not torch.isfinite(p['boxes']).all() or not torch.isfinite(p['scores']).all():
                raise RuntimeError('Nonfinite detection prediction')
            if ((p['labels'] < 0) | (p['labels'] >= 6)).any():
                raise RuntimeError('Invalid predicted class ID')
            preds.append(p)
        targets.extend(tgts)
    return preds, targets


def scalar(v):
    v = float(v)
    return v if math.isfinite(v) and v >= 0 else None


def detection_metrics(preds, targets, names):
    metric = MeanAveragePrecision(box_format='xyxy', iou_type='bbox', class_metrics=True)
    metric.update(preds, targets)
    r = metric.compute()
    ap = dict.fromkeys(names)
    for c,v in zip(torch.atleast_1d(r['classes']).tolist(),torch.atleast_1d(r['map_per_class']).tolist()):
        ap[names[c]] = scalar(v)
    return {k:scalar(r[k]) for k in ('map','map_50','map_75','mar_100')} | {'ap_per_class':ap}


def image_metrics(preds, targets, names, score_threshold):
    y = [Counter(t['labels'].tolist()).most_common(1)[0][0] for t in targets]
    p = [int(d['labels'][d['scores'].argmax()]) if len(d['scores']) and
         float(d['scores'].max()) >= score_threshold else -1 for d in preds]
    labels = list(range(len(names)))
    pr,re,f1,s = precision_recall_fscore_support(y,p,labels=labels,zero_division=0)
    present = s>0
    cond = lambda k: int(names[k].lower().endswith('-healthy')) if k>=0 else -1
    return dict(accuracy=float(accuracy_score(y,p)),img_macro_f1=float(f1[present].mean()),
        macro_f1_fixed_six=float(f1.mean()),macro_precision=float(pr[present].mean()),
        macro_recall=float(re[present].mean()),cond_macro_f1=float(f1_score(
            list(map(cond,y)),list(map(cond,p)),labels=[0,1],average='macro',zero_division=0)),
        no_detection_count=p.count(-1),img_f1_per_class={n:float(f1[i]) if present[i] else None for i,n in enumerate(names)},
        support=dict(zip(names,s.tolist())))


def evaluate(preds, targets, rows, names, threshold):
    result={}
    for part in ('all','natural','plain'):
        idx=[i for i,r in enumerate(rows) if part=='all' or r['plain']==int(part=='plain')]
        if not idx:
            continue
        p,t=[preds[i] for i in idx],[targets[i] for i in idx]
        result[part]={'n_images':len(idx)} | detection_metrics(p,t,names) | image_metrics(p,t,names,threshold)
    return result


def save_predictions(path, preds, targets, rows):
    with path.open('w',encoding='utf-8') as f:
        for p,t,r in zip(preds,targets,rows):
            f.write(json.dumps({'file':r['file'],'plain_bg':r['plain'],
                'prediction':{k:v.tolist() for k,v in p.items()},
                'target':{k:v.tolist() for k,v in t.items()}})+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=MODELS,default='fasterrcnn')
    parser.add_argument('--coco',default='data/processed/clean/unique_all.coco.json')
    parser.add_argument('--images',default='data/raw/roboflow_export')
    parser.add_argument('--splits-dir',default='data/processed/splits')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--out',required=True)
    parser.add_argument('--epochs',type=int,default=40)
    parser.add_argument('--patience',type=int,default=10)
    parser.add_argument('--batch-size',type=int,default=1)
    parser.add_argument('--workers',type=int,default=0)
    parser.add_argument('--min-size',type=int,default=512)
    parser.add_argument('--max-size',type=int,default=640)
    parser.add_argument('--lr',type=float,default=.0025)
    parser.add_argument('--clip',type=float,default=1.0)
    parser.add_argument('--image-score-threshold',type=float,default=.001)
    parser.add_argument('--smoke',action='store_true',help='One epoch, at most 8 train images and 8 natural validation images; no test evaluation')
    a=parser.parse_args()
    if min(a.epochs,a.patience,a.batch_size,a.min_size,a.max_size)<1 or a.min_size>a.max_size or a.workers<0 or a.lr<=0 or a.clip<=0 or not .001<=a.image_score_threshold<=1:
        parser.error('Invalid training configuration')
    seed_all(a.seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    names,parts=load_data(a.coco,a.images,Path(a.splits_dir)/f'split_seed{a.seed}.csv')
    print('Classes:',names,'| Device:',device,'| Splits:',{k:len(v) for k,v in parts.items()},flush=True)
    train_rows=parts['train']; valid_rows=[r for r in parts['valid'] if not r['plain']]
    if not valid_rows: raise ValueError('No natural validation images')
    if a.smoke:
        train_rows=random.Random(a.seed).sample(train_rows,min(8,len(train_rows)))
        valid_rows=random.Random(a.seed).sample(valid_rows,min(8,len(valid_rows)))
        a.epochs=1
    out=Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {out}; choose a fresh path')
    out.mkdir(parents=True,exist_ok=True)
    kw=dict(batch_size=a.batch_size,num_workers=a.workers,collate_fn=collate,
            worker_init_fn=seed_worker,persistent_workers=a.workers>0)
    train=torch.utils.data.DataLoader(LeafDataset(train_rows,True),shuffle=True,
            generator=torch.Generator().manual_seed(a.seed),**kw)
    valid=torch.utils.data.DataLoader(LeafDataset(valid_rows),shuffle=False,**kw)
    model=build_model(a.model,len(names),a.min_size,a.max_size).to(device)
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.SGD(params,lr=a.lr,momentum=.9,weight_decay=.0005)
    config=vars(a)|{'class_names':names,'device':str(device),'torch_version':torch.__version__,
        'torchvision_version':torchvision.__version__,'precision':'fp32','parameters':sum(p.numel() for p in model.parameters()),
        'trainable_parameters':sum(p.numel() for p in params),'selection_metric':'natural_valid_map','split_sizes':{k:len(v) for k,v in parts.items()}}
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    best=-1.; best_ep=0; bad=0; step=0; total=a.epochs*len(train); warmup=min(200,max(1,total//5)); history=[]
    for ep in range(1,a.epochs+1):
        model.train(); start=time.perf_counter(); losses=[]
        if device.type=='cuda': torch.cuda.reset_peak_memory_stats()
        for imgs,tgts in train:
            lr=a.lr*min(1.,(step+1)/warmup)*.5*(1+math.cos(math.pi*step/max(1,total)))
            for group in opt.param_groups: group['lr']=lr
            opt.zero_grad(set_to_none=True)
            ld=model([i.to(device) for i in imgs],device_targets(tgts,device,a.model))
            loss=sum(ld.values())
            if not torch.isfinite(loss): raise RuntimeError(f'Nonfinite loss at epoch {ep}, step {step}: {ld}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,a.clip,error_if_nonfinite=True)
            opt.step(); losses.append(float(loss.detach())); step+=1
            if a.smoke: print(f'Smoke batch {step}: loss={losses[-1]:.4f}',flush=True)
        p,t=predict(model,valid,device,a.model)
        vm=detection_metrics(p,t,names)['map']
        if vm is None: raise RuntimeError('Natural validation mAP undefined')
        peak=torch.cuda.max_memory_reserved()/2**20 if device.type=='cuda' else 0
        row=dict(epoch=ep,train_loss=float(np.mean(losses)),valid_map=vm,seconds=time.perf_counter()-start,peak_reserved_mib=peak)
        history.append(row)
        with (out/'log.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(row)); w.writeheader(); w.writerows(history)
        print(f'Epoch {ep}: loss={row["train_loss"]:.4f} natural valid mAP={vm:.4f} seconds={row["seconds"]:.1f} peak reserved MiB={peak:.0f}',flush=True)
        if vm>best:
            best,best_ep,bad=vm,ep,0
            torch.save(model.state_dict(),out/'best.pt')
        else:
            bad+=1
            if bad>=a.patience: break
    result=config|{'best_epoch':best_ep,'valid_map':best,'epochs_completed':len(history),'epoch_seconds_total':sum(r['seconds'] for r in history)}
    if not a.smoke:
        model.load_state_dict(torch.load(out/'best.pt',map_location=device,weights_only=True))
        test=torch.utils.data.DataLoader(LeafDataset(parts['test']),shuffle=False,**kw)
        p,t=predict(model,test,device,a.model)
        result['test']=evaluate(p,t,parts['test'],names,a.image_score_threshold)
        save_predictions(out/'test_predictions.jsonl',p,t,parts['test'])
        for subset,r in result['test'].items():
            print(f'{subset}: mAP={r["map"]} mAP50={r["map_50"]} image F1={r["img_macro_f1"]:.4f}',flush=True)
    (out/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print('Smoke passed (test not evaluated)' if a.smoke else 'Training and test evaluation complete', '| Saved:',out,flush=True)


if __name__=='__main__':
    main()
