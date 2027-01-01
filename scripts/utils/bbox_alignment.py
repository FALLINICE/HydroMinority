"""Draw original COCO boxes before/after EXIF correction; never edit source files.
Default: inspect the two known orientation mismatches. Run from project root.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw, ImageFont

FILES = ['19_jpg.rf.9GxRtsIND52BkGhH10QJ.jpg','15_jpg.rf.OgS3ODbxZaNC79Qa7JQT.jpg']
COLORS = ['#e41a1c','#33a02c','#377eb8','#ff7f00','#984ea3','#00a6a6']


def panel(im, anns, cats, colors, heading, coco_size):
    w,h=im.size
    im=im.copy().convert('RGB')
    im.thumbnail((850,850),Image.Resampling.LANCZOS)
    sx,sy=im.width/w,im.height/h
    d=ImageDraw.Draw(im)
    font=ImageFont.load_default()
    outside=0
    for ann in anns:
        x,y,bw,bh=ann['bbox']
        if not all(math.isfinite(v) for v in (x,y,bw,bh)) or bw<=0 or bh<=0:
            raise ValueError(f'Invalid bbox: {ann}')
        outside += int(x < -1 or y < -1 or x+bw>w+1 or y+bh>h+1)
        color=colors[ann['category_id']]
        box=(x*sx,y*sy,(x+bw)*sx,(y+bh)*sy)
        d.rectangle(box,outline=color,width=3)
        label=cats[ann['category_id']]
        tx=max(0,min(im.width-1,box[0])); ty=max(0,min(im.height-12,box[1]-13))
        d.rectangle(d.textbbox((tx,ty),label,font=font),fill='black')
        d.text((tx,ty),label,fill='white',font=font)
    canvas=Image.new('RGB',(max(400,im.width),im.height+60),'white')
    canvas.paste(im,(0,60))
    d=ImageDraw.Draw(canvas)
    d.text((8,5),heading,fill='black',font=font)
    d.text((8,22),f'Image: {w}x{h} | COCO: {coco_size[0]}x{coco_size[1]}',fill='black',font=font)
    d.text((8,39),f'Boxes: {len(anns)} | Out of bounds: {outside}',fill='black',font=font)
    return canvas,outside


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--coco',type=Path,default=Path('data/processed/clean/unique_all.coco.json'))
    p.add_argument('--images',type=Path,default=Path('data/raw/roboflow_export'))
    p.add_argument('--out',type=Path,default=Path('results/analysis/bbox_alignment'))
    p.add_argument('--files',nargs='+',default=FILES,help='Image basenames to inspect')
    a=p.parse_args()
    data=json.loads(a.coco.read_text(encoding='utf-8-sig'))
    cats={c['id']:c['name'] for c in data['categories']}
    colors={k:COLORS[i%len(COLORS)] for i,k in enumerate(sorted(cats))}
    by_name=defaultdict(list); index=defaultdict(list); anns=defaultdict(list)
    for im in data['images']: by_name[Path(im['file_name']).name].append(im)
    for ann in data['annotations']: anns[ann['image_id']].append(ann)
    wanted=set(a.files)
    for path in a.images.rglob('*'):
        if path.is_file() and path.name in wanted: index[path.name].append(path)
    a.out.mkdir(parents=True,exist_ok=True)
    report=[]
    for name in a.files:
        if len(by_name[name])!=1 or len(index[name])!=1:
            raise ValueError(f'Missing or ambiguous filename: {name}')
        meta=by_name[name][0]; boxes=anns[meta['id']]; size=(meta['width'],meta['height'])
        if not boxes: raise ValueError(f'No annotations: {name}')
        with Image.open(index[name][0]) as raw:
            orientation=raw.getexif().get(274,1)
            corrected=ImageOps.exif_transpose(raw)
            raw_size=raw.size; corrected_size=corrected.size
            before,ob1=panel(raw,boxes,cats,colors,'BEFORE: raw pixels, unchanged COCO boxes',size)
            after,ob2=panel(corrected,boxes,cats,colors,'AFTER: EXIF corrected, unchanged COCO boxes',size)
        combined=Image.new('RGB',(before.width+after.width+20,max(before.height,after.height)),'#dddddd')
        combined.paste(before,(0,0)); combined.paste(after,(before.width+20,0))
        target=a.out/(name+'.overlay.png'); combined.save(target)
        report.append({'file':name,'coco_id':meta['id'],'exif_orientation':orientation,'raw_size':str(raw_size),'corrected_size':str(corrected_size),'coco_size':str(size),'corrected_dimensions_match':corrected_size==size,'boxes':len(boxes),'outside_before':ob1,'outside_after':ob2,'visual_review':'pending','overlay':str(target)})
        print(f'{name}: EXIF={orientation}, {raw_size} -> {corrected_size}, COCO={size}, outside={ob1}->{ob2}')
        print('Saved:',target)
    with (a.out/'alignment_report.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(report[0])); writer.writeheader(); writer.writerows(report)
    print('Inspect right-hand boxes manually: dimensions and bounds do not prove alignment.')
    print('No original images or annotations modified.')


if __name__=='__main__':
    main()