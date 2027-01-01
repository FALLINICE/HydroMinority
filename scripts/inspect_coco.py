"""inspect_coco.py - summarize a COCO-format export (e.g. Roboflow).

Usage:  python inspect_coco.py "C:\\path\\to\\export" [--out inspect_out]
Finds every *coco.json under the folder (train/valid/test) and reports:
class counts per split, imbalance ratio, bbox vs polygon, box-size stats,
empty images, image-size distribution. Saves class_counts.csv + chart.
"""
import argparse, csv, json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="inspect_out")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)

    files = sorted(Path(a.root).rglob("*coco.json"))
    if not files:
        raise SystemExit("No *coco.json found under " + a.root)

    counts = defaultdict(Counter)       # split -> class -> n annotations
    img_counts = defaultdict(Counter)   # split -> class -> n images
    names = {}

    for f in files:
        split = f.parent.name
        d = json.load(open(f, encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in d["categories"]}
        names.update(cats)
        imgs = {i["id"]: i for i in d["images"]}
        anns = d["annotations"]

        n_poly = sum(1 for x in anns if x.get("segmentation"))
        n_box = sum(1 for x in anns if x.get("bbox"))
        per_img = defaultdict(set)
        rel = []
        for x in anns:
            counts[split][cats[x["category_id"]]] += 1
            per_img[x["image_id"]].add(cats[x["category_id"]])
            im = imgs[x["image_id"]]
            _, _, w, h = x["bbox"]
            rel.append(np.sqrt(w * h / (im["width"] * im["height"])))
        for s in per_img.values():
            for c in s:
                img_counts[split][c] += 1
        sizes = Counter((i["width"], i["height"]) for i in d["images"])
        empty = len(imgs) - len(per_img)

        print(f"\n=== {split}  ({f.name}) ===")
        print(f"images {len(imgs)} | annotations {len(anns)} | empty images {empty}")
        print(f"with bbox {n_box} | with segmentation {n_poly}")
        print("image sizes (top 5):", sizes.most_common(5))
        if rel:
            r = np.array(rel)
            print(f"box size / image size: median {np.median(r):.2f}, "
                  f"p10 {np.percentile(r, 10):.2f}, "
                  f"share < 0.1 (small): {(r < 0.1).mean():.1%}")

    classes = sorted(set(names.values()))
    splits = sorted(counts)
    print("\n=== Annotation counts per class ===")
    print(f"{'class':22s}" + "".join(f"{s:>9s}" for s in splits) + f"{'total':>9s}")
    tot = Counter()
    rows = []
    for c in classes:
        vals = [counts[s][c] for s in splits]
        tot[c] = sum(vals)
        print(f"{c:22s}" + "".join(f"{v:9d}" for v in vals) + f"{tot[c]:9d}")
        rows.append([c] + vals + [tot[c]])
    nz = [v for v in tot.values() if v > 0]
    if nz:
        print(f"\nImbalance ratio (max/min): {max(nz) / min(nz):.1f}")
        print("Minority candidates (<10% of largest class):",
              [c for c in classes if 0 < tot[c] < 0.1 * max(nz)])

    with open(out / "class_counts.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["class"] + splits + ["total"])
        w.writerows(rows)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(classes, [tot[c] for c in classes], color="#4472c4")
    ax.set_ylabel("annotations"); ax.set_title("Class distribution")
    plt.xticks(rotation=30, ha="right"); plt.tight_layout()
    plt.savefig(out / "class_distribution.png", dpi=150)
    print(f"\nSaved {out/'class_counts.csv'} and {out/'class_distribution.png'}")


if __name__ == "__main__":
    main()
