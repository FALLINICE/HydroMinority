"""Read-only audit of COCO image dimensions and bounding-box coordinates."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image, ImageOps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--coco', default='data/processed/clean/unique_all.coco.json')
    p.add_argument('--images', default='data/raw/roboflow_export')
    p.add_argument('--out', default='results/analysis/coco_dimension_audit.csv')
    a = p.parse_args()
    data = json.loads(Path(a.coco).read_text(encoding='utf-8-sig'))
    index = defaultdict(list)
    for f in Path(a.images).rglob('*'):
        if f.is_file() and f.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp'}:
            index[f.name].append(f)
    boxes = defaultdict(list)
    for ann in data['annotations']:
        boxes[ann['image_id']].append(ann['bbox'])
    def outside(bs, w, h):
        if not w or not h: return None
        return sum(not all(math.isfinite(v) for v in (x,y,bw,bh)) or bw<=0 or bh<=0 or x < -1 or y < -1 or x+bw>w+1 or y+bh>h+1 for x,y,bw,bh in bs)
    rows=[]
    for im in data['images']:
        name=Path(im['file_name']).name; cw=im.get('width'); ch=im.get('height'); paths=index[name]; bs=boxes[im['id']]
        r=dict(file=name,coco_width=cw,coco_height=ch,actual_width=None,actual_height=None,exif_orientation=None,scale_x=None,scale_y=None,boxes=len(bs),boxes_outside_coco=outside(bs,cw,ch),boxes_outside_actual=None,status='',path='; '.join(map(str,paths)))
        if len(paths)!=1: r['status']='missing' if not paths else 'ambiguous'
        else:
            try:
                with Image.open(paths[0]) as img:
                    w,h=img.size; orientation=img.getexif().get(274,1)
                r.update(actual_width=w,actual_height=h,exif_orientation=orientation,boxes_outside_actual=outside(bs,w,h))
                if not cw or not ch: r['status']='missing_coco_dimensions'
                else:
                    sx,sy=w/cw,h/ch; r.update(scale_x=sx,scale_y=sy)
                    if (cw,ch)==(w,h): r['status']='match'
                    elif (cw,ch)==(h,w) and orientation in (5,6,7,8): r['status']='possible_exif_rotation'
                    elif abs(sx-sy)/max(sx,sy)<.01: r['status']='same_aspect_resize_candidate'
                    else: r['status']='different_aspect_or_geometry'
            except Exception as e: r['status']='unreadable: '+str(e)
        rows.append(r)
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print('Images:',len(rows)); print('Status counts:',dict(Counter(r['status'] for r in rows)))
    print('Images with out-of-bounds boxes in COCO dimensions:',sum(bool(r['boxes_outside_coco']) for r in rows))
    print('Images with out-of-bounds boxes in actual dimensions:',sum(bool(r['boxes_outside_actual']) for r in rows))
    for r in [r for r in rows if r['status']!='match'][:10]:
        print(r['file'], f"COCO={r['coco_width']}x{r['coco_height']}", f"actual={r['actual_width']}x{r['actual_height']}", 'EXIF=',r['exif_orientation'],r['status'])
    print('Saved:',out)
    print('No images or annotations modified. Dimension checks alone cannot establish correct box alignment.')

if __name__=='__main__': main()