"""check_duplicates.py - find exact and near-duplicate images in a COCO export
and measure how many groups leak across train / valid / test.

Usage:
    python scripts\\check_duplicates.py data\\raw\\roboflow_export --out results\\dupes
    python scripts\\check_duplicates.py data\\raw\\roboflow_export --thresh 8

Method: 64-bit difference hash (dHash) of each image and of its mirror image;
two images are linked when the Hamming distance is <= --thresh. Linked images
are merged into groups (union-find). Exact byte-identical files are found with MD5.

Outputs (in --out):
    image_groups.csv      one row per image: split, group_id, md5, classes  (used later for splitting)
    duplicate_groups.csv  one row per group with 2+ images
    cross_split_groups.png  contact sheet of groups that span splits (check by eye!)
"""
import argparse, csv, hashlib, json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

SKIP_CLASSES = {"Combining"}


def load_images(root):
    rows = []
    for f in sorted(Path(root).rglob("*coco.json")):
        d = json.load(open(f, encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in d["categories"]}
        by_img = defaultdict(set)
        for a in d["annotations"]:
            n = cats[a["category_id"]]
            if n not in SKIP_CLASSES:
                by_img[a["image_id"]].add(n)
        for im in d["images"]:
            rows.append(dict(path=f.parent / im["file_name"], split=f.parent.name,
                             file=im["file_name"],
                             classes=sorted(by_img.get(im["id"], []))))
    return rows


def read_gray(path):
    data = np.fromfile(str(path), dtype=np.uint8)      # safe for non-ASCII paths
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    return img


def dhash_bits(gray):
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).flatten().astype(np.float32)


class UF:
    def __init__(self, n): self.p = list(range(n))
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb: self.p[rb] = ra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="results/dupes")
    ap.add_argument("--thresh", type=int, default=6, help="max Hamming distance (of 64)")
    ap.add_argument("--exact-only", action="store_true",
                    help="group only byte-identical files (no perceptual merging)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    rows = load_images(a.root)
    print(f"Hashing {len(rows)} images ...")
    keep, H, Hf = [], [], []
    for r in rows:
        g = read_gray(r["path"])
        if g is None:
            print("  unreadable:", r["path"]); continue
        r["md5"] = hashlib.md5(Path(r["path"]).read_bytes()).hexdigest()
        H.append(dhash_bits(g)); Hf.append(dhash_bits(g[:, ::-1].copy()))
        keep.append(r)
    rows = keep
    H, Hf = np.stack(H), np.stack(Hf)
    n = len(rows)

    uf = UF(n)
    by_md5 = defaultdict(list)
    for i, r in enumerate(rows): by_md5[r["md5"]].append(i)
    n_exact = 0
    for idx in by_md5.values():
        for j in idx[1:]: uf.union(idx[0], j)
        n_exact += len(idx) - 1

    # ---- exact-duplicate statistics (reliable, no chaining) ----
    ex = [v for v in by_md5.values() if len(v) > 1]
    ex_cross = [v for v in ex if len({rows[i]["split"] for i in v}) > 1]
    ex_conf = [v for v in ex if len({tuple(rows[i]["classes"]) for i in v}) > 1]
    ex_test = sum(sum(rows[i]["split"] == "test" for i in v) for v in ex
                  if any(rows[i]["split"] == "train" for i in v))
    ex_valid = sum(sum(rows[i]["split"] == "valid" for i in v) for v in ex
                   if any(rows[i]["split"] == "train" for i in v))
    print("\n=== Exact (byte-identical) duplicates ===")
    print(f"unique file contents         : {len(by_md5)} of {n} images")
    print(f"groups with 2+ copies        : {len(ex)}  (largest: {max((len(v) for v in ex), default=1)})")
    print(f"groups spanning >1 split     : {len(ex_cross)}")
    print(f"test images with exact twin in train : {ex_test}")
    print(f"valid images with exact twin in train: {ex_valid}")
    print(f"exact groups with conflicting labels : {len(ex_conf)}")

    # Hamming distance via matrix products, in chunks to save memory
    Hc, Hfc = 1 - H, 1 - Hf
    for s in range(0, 0 if a.exact_only else n, 500):
        e = min(s + 500, n)
        d = H[s:e] @ Hc.T + Hc[s:e] @ H.T            # distance to original hashes
        df = H[s:e] @ Hfc.T + Hc[s:e] @ Hf.T         # distance to mirrored hashes
        dm = np.minimum(d, df)
        ii, jj = np.where(dm <= a.thresh)
        for i, j in zip(ii + s, jj):
            if i < j: uf.union(int(i), int(j))

    groups = defaultdict(list)
    for i in range(n): groups[uf.find(i)].append(i)
    gid = {root: k for k, root in enumerate(sorted(groups, key=lambda r: -len(groups[r])))}
    for root, idx in groups.items():
        for i in idx: rows[i]["group"] = gid[root]

    # ---- reports ----
    dup_groups = {g: idx for g, idx in groups.items() if len(idx) > 1}
    cross, conflict = [], []
    leak_test = leak_valid = 0
    for g, idx in dup_groups.items():
        splits = {rows[i]["split"] for i in idx}
        if len(splits) > 1: cross.append(g)
        if len({tuple(rows[i]["classes"]) for i in idx}) > 1: conflict.append(g)
        sp = [rows[i]["split"] for i in idx]
        if "train" in sp:
            leak_test += sp.count("test"); leak_valid += sp.count("valid")
    in_dup = sum(len(v) for v in dup_groups.values())

    print("\n=== Duplicate report ===")
    print(f"images analysed              : {n}")
    print(f"exact (byte-identical) copies: {n_exact}")
    print(f"groups with 2+ images        : {len(dup_groups)}  ({in_dup} images, {in_dup/n:.1%})")
    print(f"largest group size           : {max((len(v) for v in groups.values()), default=1)}")
    print(f"groups spanning >1 split     : {len(cross)}")
    print(f"test images with a twin in train : {leak_test}")
    print(f"valid images with a twin in train: {leak_valid}")
    print(f"groups with conflicting labels   : {len(conflict)}  (same image, different classes)")
    print("group size histogram:", sorted(Counter(len(v) for v in groups.values()).items()))

    with open(out / "image_groups.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["file", "split", "group_id", "md5", "classes"])
        for r in rows: w.writerow([r["file"], r["split"], r["group"], r["md5"], "|".join(r["classes"])])
    with open(out / "duplicate_groups.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["group_id", "size", "splits", "cross_split", "label_conflict", "files"])
        for g in sorted(dup_groups, key=lambda g: -len(dup_groups[g])):
            idx = dup_groups[g]
            w.writerow([gid[g], len(idx), "|".join(sorted({rows[i]["split"] for i in idx})),
                        g in cross, g in conflict, "|".join(rows[i]["file"] for i in idx)])

    # contact sheet of the biggest cross-split groups, to verify by eye
    sheet = []
    for g in sorted(cross, key=lambda g: -len(dup_groups[g]))[:12]:
        tiles = []
        for i in dup_groups[g][:6]:
            im = cv2.imdecode(np.fromfile(str(rows[i]["path"]), dtype=np.uint8), cv2.IMREAD_COLOR)
            t = cv2.resize(im, (160, 160))
            cv2.putText(t, rows[i]["split"], (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            tiles.append(t)
        while len(tiles) < 6: tiles.append(np.zeros((160, 160, 3), np.uint8))
        sheet.append(np.hstack(tiles))
    if sheet:
        cv2.imwrite(str(out / "cross_split_groups.png"), np.vstack(sheet))
    print(f"\nSaved reports to {out}")


if __name__ == "__main__":
    main()