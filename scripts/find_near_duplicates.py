"""find_near_duplicates.py - find near-identical leaves among the unique clean images.

Step 1 (calibrate): run once, look at similarity_bands.png to see at which
cosine similarity two images stop being "the same leaf".
Step 2 (group):     re-run with --thresh <value> to write the groups.

Usage:
    python scripts\\find_near_duplicates.py data\\raw\\roboflow_export ^
        --coco data\\processed\\clean\\unique_all.coco.json --out results\\near_dupes
    python scripts\\find_near_duplicates.py data\\raw\\roboflow_export ^
        --coco data\\processed\\clean\\unique_all.coco.json --out results\\near_dupes --thresh 0.95

Needs: torch, torchvision, pillow, scipy, tqdm, opencv-python, numpy
       (pip install scipy   if it is missing)

Method: ResNet-50 (ImageNet) global features of each image and of its mirror
image; similarity = max cosine similarity over (original, mirrored). Groups use
COMPLETE linkage, so every pair inside a group is at least --thresh similar
(no chaining, unlike single-linkage hashing).
"""
import argparse, csv, json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


def load_items(root, coco_path):
    d = json.load(open(coco_path, encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    cls = defaultdict(set)
    for a in d["annotations"]:
        cls[a["image_id"]].add(cats[a["category_id"]])
    items = []
    for im in d["images"]:
        items.append(dict(file=im["file_name"], path=Path(root) / im["file_name"],
                          classes=sorted(cls[im["id"]])))
    return items


class ImgDS:
    """Map-style dataset defined at module level so Windows worker processes can pickle it."""
    def __init__(self, paths, tf):
        self.paths, self.tf = [str(p) for p in paths], tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        return self.tf(Image.open(self.paths[i]).convert("RGB"))


def extract_features(paths, batch_size=64, workers=4):
    import torch, torchvision
    import torchvision.transforms as T
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("feature extraction on", device)
    m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = torch.nn.Identity()
    m.eval().to(device)
    F, Ff = [], []
    with torch.no_grad():
        for x in tqdm(DataLoader(ImgDS(paths, tf), batch_size=batch_size, num_workers=workers)):
            x = x.to(device)
            F.append(m(x).float().cpu()); Ff.append(m(x.flip(-1)).float().cpu())
    norm = torch.nn.functional.normalize
    return norm(torch.cat(F), dim=1).numpy(), norm(torch.cat(Ff), dim=1).numpy()


def similarity(F, Ff):
    S = np.maximum(F @ F.T, F @ Ff.T)
    S = np.maximum(S, S.T)
    np.fill_diagonal(S, -1.0)
    return S


def is_plain_background(path, frac=0.25):
    """True for background-removed / studio images: a large share of near-black
    or near-white pixels (these inflate global-feature similarity)."""
    im = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None: return False
    im = cv2.resize(im, (96, 96), interpolation=cv2.INTER_AREA)
    black = (im.max(axis=2) < 12).mean()
    white = (im.min(axis=2) > 245).mean()
    return bool(max(black, white) > frac)


def save_group_preview(members, items, out, n_groups=12, per_row=6, size=128,
                       name="group_preview.png", show_classes=False):
    rows = []
    for gid, idx in sorted(members.items(), key=lambda kv: -len(kv[1])):
        if len(idx) < 2: continue
        tiles = []
        for k, i in enumerate(idx[:per_row]):
            if show_classes:
                lab = "+".join(c.replace("Diseased", "D").replace("Healthy", "H")
                               for c in items[i]["classes"])
                tiles.append(thumb(items[i]["path"], lab, size, 0.35))
            else:
                tiles.append(thumb(items[i]["path"], f"g{gid} n={len(idx)}" if k == 0 else "", size))
        while len(tiles) < per_row: tiles.append(np.zeros((size, size, 3), np.uint8))
        rows.append(np.hstack(tiles))
        if len(rows) == n_groups: break
    if rows: cv2.imwrite(str(out / name), np.vstack(rows))


def thumb(path, label, size=192, scale=0.5):
    im = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    im = cv2.resize(im, (size, size))
    cv2.putText(im, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 255), 1)
    return im


def make_bands(S, items, out, per_band=8, seed=0):
    bands = [(0.98, 1.01), (0.95, 0.98), (0.92, 0.95), (0.90, 0.92), (0.85, 0.90)]
    iu = np.triu_indices(len(items), k=1)
    vals = S[iu]
    rng = np.random.default_rng(seed)
    print("\nImage pairs per similarity band:")
    sheets = []
    for lo, hi in bands:
        sel = np.where((vals >= lo) & (vals < hi))[0]
        print(f"  [{lo:.2f}, {min(hi, 1.0):.2f}) : {len(sel)} pairs")
        if len(sel) == 0: continue
        pick = rng.choice(sel, size=min(per_band, len(sel)), replace=False)
        rows = []
        for k in pick:
            i, j = iu[0][k], iu[1][k]
            rows.append(np.hstack([thumb(items[i]["path"], f"band {lo:.2f}-{min(hi,1.0):.2f}  s={vals[k]:.3f}"),
                                   thumb(items[j]["path"], "")]))
        # two pairs per sheet row
        if len(rows) % 2: rows.append(np.zeros_like(rows[0]))
        sheets.append(np.vstack([np.hstack(rows[r:r + 2]) for r in range(0, len(rows), 2)]))
    for n, sh in enumerate(sheets):
        cv2.imwrite(str(out / f"similarity_band_{n}.png"), sh)
    print(f"Saved {len(sheets)} band sheets (similarity_band_*.png). Look at them: "
          "choose the highest band that still shows the SAME leaf.")


def group_images(S, thresh):
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    D = np.clip(1.0 - S, 0, None)
    np.fill_diagonal(D, 0.0)
    Z = linkage(squareform(D, checks=False), method="complete")
    return fcluster(Z, t=1.0 - thresh, criterion="distance")


def merge_close_clusters(labels, S, link):
    """Also merge clusters that contain any pair with similarity >= link
    (complete linkage can split true duplicates that differ a bit more)."""
    parent = {}
    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    ii, jj = np.where(np.triu(S >= link, k=1))
    for i, j in zip(ii, jj):
        ra, rb = find(int(labels[i])), find(int(labels[j]))
        if ra != rb: parent[rb] = ra
    return np.array([find(int(l)) for l in labels])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="export root (folder that contains train/valid/test)")
    ap.add_argument("--coco", required=True, help="unique_all.coco.json from build_clean_dataset.py")
    ap.add_argument("--out", default="results/near_dupes")
    ap.add_argument("--thresh", type=float, default=None,
                    help="cosine similarity for 'same leaf' (set after looking at the band sheets)")
    ap.add_argument("--link-thresh", type=float, default=0.97,
                    help="also merge clusters joined by any pair this similar (0 = off)")
    ap.add_argument("--plain-penalty", type=float, default=0.03,
                    help="extra similarity required when BOTH images are plain-background cut-outs")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    items = load_items(a.root, a.coco)
    cache = out / "features.npz"
    F = Ff = None
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["files"]) == [it["file"] for it in items]:
            F, Ff = z["F"], z["Ff"]; print("loaded cached features")
    if F is None:
        F, Ff = extract_features([it["path"] for it in items], a.batch_size, a.workers)
        np.savez(cache, F=F, Ff=Ff, files=np.array([it["file"] for it in items]))
    S = similarity(F, Ff)

    nn = S.max(axis=1)
    print(f"\nimages: {len(items)} | nearest-neighbour similarity: "
          f"median {np.median(nn):.3f}, p90 {np.percentile(nn, 90):.3f}, "
          f"share >= 0.95: {(nn >= 0.95).mean():.1%}")
    make_bands(S, items, out)

    if a.thresh is None:
        print("\nNo --thresh given: calibration only. Re-run with --thresh to write groups.")
        return

    plain = np.array([is_plain_background(it["path"]) for it in items])
    print(f"\nplain-background (cut-out / studio) images: {plain.sum()} ({plain.mean():.1%})")
    per_cls = defaultdict(lambda: [0, 0])
    for it, pl in zip(items, plain):
        for c in it["classes"]:
            per_cls[c][0] += int(pl); per_cls[c][1] += 1
    print("share of plain-background images per class (shortcut check):")
    for c in sorted(per_cls):
        k, n = per_cls[c]
        print(f"  {c:18s} {k:4d} / {n:4d}  = {k / n:5.1%}")
    S = S - a.plain_penalty * np.outer(plain, plain)
    print(f"threshold: {a.thresh} for natural photos, {a.thresh + a.plain_penalty:.2f} for plain-background pairs")

    g = group_images(S, a.thresh)
    n_complete = len(set(g.tolist()))
    if a.link_thresh and a.link_thresh > 0:
        g = merge_close_clusters(g, S, a.link_thresh)
        print(f"complete-linkage clusters: {n_complete} -> {len(set(g.tolist()))} "
              f"after merging clusters linked at >= {a.link_thresh}")
    members = defaultdict(list)
    for i, gid in enumerate(g): members[int(gid)].append(i)
    sizes = Counter(len(v) for v in members.values())
    multi = {k: v for k, v in members.items() if len(v) > 1}
    conflict = [k for k, v in multi.items() if len({tuple(items[i]["classes"]) for i in v}) > 1]

    print(f"\n=== Grouping at similarity >= {a.thresh} (complete linkage) ===")
    print(f"groups (independent units)        : {len(members)}  for {len(items)} images")
    print(f"groups with 2+ images             : {len(multi)}  ({sum(len(v) for v in multi.values())} images)")
    print(f"largest group                     : {max(len(v) for v in members.values())}")
    print(f"groups with differing class sets  : {len(conflict)}")
    print("group size histogram:", sorted(sizes.items()))

    with open(out / "near_groups.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["file", "group_id", "group_size", "plain_bg", "classes"])
        for gid, idx in members.items():
            for i in idx: w.writerow([items[i]["file"], gid, len(idx), int(plain[i]), "|".join(items[i]["classes"])])
    save_group_preview(members, items, out)
    if conflict:
        save_group_preview({k: multi[k] for k in conflict}, items, out, n_groups=20,
                           name="conflict_groups_preview.png", show_classes=True)
        print(f"Saved conflict_groups_preview.png ({len(conflict)} groups with differing class sets)")
    print(f"Saved {out / 'near_groups.csv'} and group_preview.png (check the biggest groups by eye)")


if __name__ == "__main__":
    main()