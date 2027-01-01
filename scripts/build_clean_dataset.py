"""build_clean_dataset.py - collapse byte-identical copies into unique images,
set aside images where overlapping boxes carry different classes, and report the real
class distribution of the clean set.

Usage:
    python scripts\\build_clean_dataset.py data\\raw\\roboflow_export --out data\\processed\\clean

Outputs (in --out):
    unique_all.coco.json   COCO file of unique, non-conflicting images
                           (file_name is relative to the export root, e.g. train/xyz.jpg)
    clean_manifest.csv     one row per unique image: path, md5, classes, n_boxes,
                           n_copies, splits_seen, status (kept / conflict)
    conflicts.csv          images set aside because copies disagree on labels
                           (review these by hand later)
"""
import argparse, csv, hashlib, json
from collections import Counter, defaultdict
from pathlib import Path

SKIP_CLASSES = {"Combining"}
SPLIT_ORDER = {"train": 0, "valid": 1, "test": 2}


def load(root):
    root = Path(root)
    items = []
    for f in sorted(root.rglob("*coco.json")):
        d = json.load(open(f, encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in d["categories"]}
        anns = defaultdict(list)
        for a in d["annotations"]:
            name = cats[a["category_id"]]
            if name in SKIP_CLASSES:
                continue
            anns[a["image_id"]].append(dict(cls=name, bbox=a["bbox"],
                                            seg=a.get("segmentation") or []))
        for im in d["images"]:
            p = f.parent / im["file_name"]
            items.append(dict(path=p, rel=p.relative_to(root).as_posix(),
                              split=f.parent.name, w=im["width"], h=im["height"],
                              anns=anns.get(im["id"], [])))
    return items


def iou(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def merge_copies(copies, thr):
    """Union of boxes over all copies of one image. Boxes that overlap (IoU>=thr)
    and share a class are the same object; overlapping boxes with different
    classes are a real label conflict. Non-overlapping boxes are complementary."""
    merged, conflict, changed = [], False, False
    for ci, c in enumerate(copies):
        for x in c["anns"]:
            hit = next((m for m in merged if iou(m["bbox"], x["bbox"]) >= thr), None)
            if hit is None:
                merged.append(dict(x))
                if ci > 0:
                    changed = True
            elif hit["cls"] != x["cls"]:
                conflict = True
    return merged, conflict, changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="data/processed/clean")
    ap.add_argument("--iou", type=float, default=0.5,
                    help="IoU above which two boxes count as the same object")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    items = load(a.root)
    groups = defaultdict(list)
    for it in items:
        it["md5"] = hashlib.md5(it["path"].read_bytes()).hexdigest()
        groups[it["md5"]].append(it)

    kept, conflicts, manifest = [], [], []
    for md5, copies in groups.items():
        copies.sort(key=lambda c: (SPLIT_ORDER.get(c["split"], 9), c["rel"]))
        rep = copies[0]
        merged, conflict, changed = merge_copies(copies, a.iou)
        status = "conflict" if conflict else ("merged" if changed else "kept")
        classes = sorted({x["cls"] for x in merged})
        row = dict(file=rep["rel"], md5=md5, classes="|".join(classes),
                   n_boxes=len(merged), n_copies=len(copies),
                   splits_seen="|".join(sorted({c["split"] for c in copies})),
                   status=status)
        manifest.append(row)
        if status != "conflict" and merged:
            kept.append(dict(rep, anns=merged))
        else:
            conflicts.append((row, [sorted({x["cls"] for x in c["anns"]}) for c in copies]))

    # ---- write COCO file of unique, consistent images ----
    names = sorted({x["cls"] for it in kept for x in it["anns"]})
    cid = {n: i + 1 for i, n in enumerate(names)}
    coco = dict(categories=[dict(id=cid[n], name=n) for n in names],
                images=[], annotations=[])
    aid = 1
    for i, it in enumerate(kept, 1):
        coco["images"].append(dict(id=i, file_name=it["rel"], width=it["w"], height=it["h"]))
        for x in it["anns"]:
            coco["annotations"].append(dict(id=aid, image_id=i, category_id=cid[x["cls"]],
                                            bbox=x["bbox"], area=x["bbox"][2] * x["bbox"][3],
                                            iscrowd=0, segmentation=x["seg"]))
            aid += 1
    json.dump(coco, open(out / "unique_all.coco.json", "w", encoding="utf-8"))

    with open(out / "clean_manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest[0].keys()))
        w.writeheader(); w.writerows(manifest)
    with open(out / "conflicts.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "md5", "n_copies", "labels_per_copy"])
        for row, labs in conflicts:
            w.writerow([row["file"], row["md5"], row["n_copies"], " ; ".join("+".join(l) for l in labs)])

    # ---- report ----
    n_img, n_ann = Counter(), Counter()
    for it in kept:
        for c in {x["cls"] for x in it["anns"]}: n_img[c] += 1
        for x in it["anns"]: n_ann[x["cls"]] += 1
    print(f"\nraw images                : {len(items)}")
    print(f"unique contents           : {len(groups)}")
    n_merged = sum(1 for r in manifest if r["status"] == "merged")
    print(f"copies with complementary boxes merged: {n_merged}")
    print(f"set aside (real conflicts/empty): {len(conflicts)}")
    print(f"clean unique images       : {len(kept)}   boxes: {len(coco['annotations'])}")
    print("\nclass                    images   boxes")
    for n in names:
        print(f"{n:22s} {n_img[n]:8d} {n_ann[n]:8d}")
    vals = [n_img[n] for n in names if n_img[n]]
    print(f"\nimbalance ratio (images, max/min): {max(vals) / min(vals):.1f}")
    multi = sum(1 for it in kept if len({x['cls'] for x in it['anns']}) > 1)
    print(f"images with more than one class  : {multi}")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()