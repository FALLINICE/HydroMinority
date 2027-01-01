"""HydroMinority RT-DETR fine-tuning. Place beside train_detector.py.
Run from repository root. Reuses the existing split loader and evaluator.
Smoke mode does not evaluate test data.
"""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
import torchvision
import transformers
from transformers import RTDetrForObjectDetection, RTDetrImageProcessor
from torchvision.transforms import functional as TF
from train_detector import (LeafDataset as BaseDataset, load_data, seed_all,
    seed_worker, collate, detection_metrics, evaluate, save_predictions)


class LeafDataset(BaseDataset):
    # Match the one-pixel tolerance used for the completed detector experiments.
    def target(self, i):
        row = self.rows[i]
        boxes = torch.tensor([b for b,l in row['objects']], dtype=torch.float32)
        labels = torch.tensor([l for b,l in row['objects']], dtype=torch.int64)
        w,h = row['size']
        if not torch.isfinite(boxes).all():
            raise ValueError(f'Nonfinite bbox: {row["file"]}')
        if ((boxes[:,0] < -1) | (boxes[:,1] < -1) |
            (boxes[:,2] > w+1) | (boxes[:,3] > h+1)).any():
            raise ValueError(f'Out-of-bounds bbox: {row["file"]}')
        boxes[:,0::2].clamp_(0,w)
        boxes[:,1::2].clamp_(0,h)
        if (boxes[:,2:] <= boxes[:,:2]).any():
            raise ValueError(f'Degenerate bbox: {row["file"]}')
        return {'boxes':boxes,'labels':labels}


def build_model(a,names):
    return RTDetrForObjectDetection.from_pretrained(
        a.checkpoint, revision=a.revision, num_labels=len(names),
        id2label=dict(enumerate(names)), label2id={n:i for i,n in enumerate(names)},
        ignore_mismatched_sizes=True, disable_custom_kernels=True,
        eval_size=None, anchor_image_size=None)


def prepare_images(imgs,size,device,processor):
    # Shared loader returns float RGB tensors already scaled to [0,1].
    # Stretch to checkpoint's square input; normalized boxes remain invariant.
    x=torch.stack([TF.resize(im,[size,size],antialias=True) for im in imgs]).to(device)
    if processor.do_normalize:
        mean=torch.as_tensor(processor.image_mean,device=device).view(1,3,1,1)
        std=torch.as_tensor(processor.image_std,device=device).view(1,3,1,1)
        x=(x-mean)/std
    return x


def prepare_targets(imgs,tgts,device):
    result=[]
    for im,t in zip(imgs,tgts):
        h,w=im.shape[-2:]
        b=t['boxes'].to(device)
        center=(b[:,:2]+b[:,2:])/2
        wh=b[:,2:]-b[:,:2]
        scale=b.new_tensor([w,h,w,h])
        result.append({'boxes':torch.cat([center,wh],dim=1)/scale,
                       'class_labels':t['labels'].to(device)})
    return result


@torch.inference_mode()
def predict(model,loader,device,size,processor):
    model.eval()
    preds,targets=[],[]
    for imgs,tgts in loader:
        outputs=model(pixel_values=prepare_images(imgs,size,device,processor))
        sizes=torch.tensor([im.shape[-2:] for im in imgs],device=device)
        decoded=processor.post_process_object_detection(outputs,threshold=.001,target_sizes=sizes)
        for p,im in zip(decoded,imgs):
            p={k:p[k].detach().cpu() for k in ('boxes','scores','labels')}
            if not torch.isfinite(p['boxes']).all() or not torch.isfinite(p['scores']).all():
                raise RuntimeError('Nonfinite detection prediction')
            if ((p['labels']<0)|(p['labels']>=6)).any():
                raise RuntimeError('Invalid predicted class ID')
            h,w=im.shape[-2:]
            p['boxes'][:,0::2].clamp_(0,w)
            p['boxes'][:,1::2].clamp_(0,h)
            keep=(p['boxes'][:,2:]>p['boxes'][:,:2]).all(dim=1)
            p={k:v[keep] for k,v in p.items()}
            idx=p['scores'].argsort(descending=True)[:100]
            preds.append({k:v[idx] for k,v in p.items()})
        targets.extend(tgts)
    return preds,targets


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',default='PekingU/rtdetr_r18vd')
    parser.add_argument('--size',type=int,default=640)
    parser.add_argument('--revision',default='main')
    parser.add_argument('--coco',default='data/processed/clean/unique_all.coco.json')
    parser.add_argument('--images',default='data/raw/roboflow_export')
    parser.add_argument('--splits-dir',default='data/processed/splits')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--out',required=True)
    parser.add_argument('--epochs',type=int,default=40)
    parser.add_argument('--patience',type=int,default=10)
    parser.add_argument('--batch-size',type=int,default=1)
    parser.add_argument('--workers',type=int,default=0)
    parser.add_argument('--lr',type=float,default=.0001)
    parser.add_argument('--clip',type=float,default=1.0)
    parser.add_argument('--image-score-threshold',type=float,default=.001)
    parser.add_argument('--smoke',action='store_true',help='One epoch, at most 8 train images and 8 natural validation images; no test evaluation')
    a=parser.parse_args()
    if min(a.epochs,a.patience,a.batch_size,a.size)<1 or a.size%32!=0 or a.size<320 or a.workers<0 or a.lr<=0 or a.clip<=0 or not .001<=a.image_score_threshold<=1:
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
    model=build_model(a,names).to(device)
    processor=RTDetrImageProcessor.from_pretrained(a.checkpoint,revision=a.revision)
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=.0001)
    config=vars(a)|{'model':'rtdetr','transformers_version':transformers.__version__,'checkpoint_commit':getattr(model.config,'_commit_hash',None),'optimizer':'AdamW','weight_decay':.0001,'resize':'square','max_detections':100}|{'class_names':names,'device':str(device),'torch_version':torch.__version__,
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
            output=model(pixel_values=prepare_images(imgs,a.size,device,processor),labels=prepare_targets(imgs,tgts,device))
            loss=output.loss
            if not torch.isfinite(loss): raise RuntimeError(f'Nonfinite loss at epoch {ep}, step {step}: {output.loss_dict}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,a.clip,error_if_nonfinite=True)
            opt.step(); losses.append(float(loss.detach())); step+=1
            if a.smoke or step % 50 == 0: print(f'Epoch {ep} batch {(step-1)%len(train)+1}/{len(train)}: loss={losses[-1]:.4f}',flush=True)
        p,t=predict(model,valid,device,a.size,processor)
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
        p,t=predict(model,test,device,a.size,processor)
        result['test']=evaluate(p,t,parts['test'],names,a.image_score_threshold)
        save_predictions(out/'test_predictions.jsonl',p,t,parts['test'])
        for subset,r in result['test'].items():
            print(f'{subset}: mAP={r["map"]} mAP50={r["map_50"]} image F1={r["img_macro_f1"]:.4f}',flush=True)
    (out/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print('Smoke passed (test not evaluated)' if a.smoke else 'Training and test evaluation complete', '| Saved:',out,flush=True)


if __name__=='__main__':
    main()
