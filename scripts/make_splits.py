"""make_splits.py - leakage-free train / valid / test splits.

1. Whole near-duplicate groups go to one split (StratifiedGroupKFold).
   Stratum = image class (+ plain-background flag), so every split keeps the
   class mix and the background mix.
2. Leakage purge: every valid/test image is compared directly with the images of
   the other splits (deep-feature similarity); images with a close match are
   dropped from the evaluation split. This catches twins the grouping missed.

Usage:
    python scripts\\make_splits.py --coco data\\processed\\clean\\unique_all.coco.json ^
        --groups results\\near_dupes\\near_groups.csv ^
        --features results\\near_dupes\\features.npz ^
        --out data\\processed\\splits --seeds 42 43 44 45 46

Outputs: split_seed<N>.csv per seed (file, split, group_id, classes, plain_bg),
         dropped_seed<N>.csv (purged images), and a printed report.
"""
import argparse, csv, json, warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", message="The least populated class")


def load_table(coco_path, groups_path):
    d = json.load(open(coco_path, encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    boxes = defaultdict(Counter)
    for a in d["annotations"]:
        boxes[a["image_id"]][cats[a["category_id"]]] += 1
    info = {r["file"]: r for r in csv.DictReader(open(groups_path, encoding="utf-8"))}
    rows = []
    for im in d["images"]:
        g = info[im["file_name"]]
        rows.append(dict(file=im["file_name"], group=int(g["group_id"]),
                         plain=int(g["plain_bg"]), classes=sorted(boxes[im["id"]]),
                         boxes=boxes[im["id"]]))
    return rows


def carve(idx, y, groups, n_splits, seed):
    from sklearn.model_selection import StratifiedGroupKFold
    sg = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    keep, held = next(sg.split(idx, y[idx], groups[idx]))
    return idx[keep], idx[held]


def purge(split, S, plain, thr, penalty):
    """Return indices to drop: valid/test images that match an image in another split."""
    Sa = S - penalty * np.outer(plain, plain)
    close = Sa >= thr
    drop = set()
    n = len(split)
    ii, jj = np.where(np.triu(close, k=1))
    for i, j in zip(ii, jj):
        if split[i] == split[j]:
            continue
        pair = {split[i], split[j]}
        if "train" in pair:
            drop.add(i if split[i] != "train" else j)
        else:                                   # valid vs test twin: drop the valid one
            drop.add(i if split[i] == "valid" else j)
    return sorted(drop)


def report(rows, split, title):
    print(f"\n--- {title} ---")
    names = sorted({c for r in rows for c in r["classes"]})
    print(f"{'split':6s} {'images':>7s} {'plain%':>7s} " + " ".join(f"{n[:13]:>13s}" for n in names))
    for sp in ["train", "valid", "test"]:
        idx = [i for i, s in enumerate(split) if s == sp]
        if not idx:
            continue
        cnt = Counter(c for i in idx for c in rows[i]["classes"])
        pl = np.mean([rows[i]["plain"] for i in idx])
        print(f"{sp:6s} {len(idx):7d} {pl:7.1%} " + " ".join(f"{cnt[n]:13d}" for n in names))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--groups", required=True, help="near_groups.csv")
    ap.add_argument("--features", default=None, help="features.npz (enables the leakage purge)")
    ap.add_argument("--out", default="data/processed/splits")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--purge-thresh", type=float, default=0.90)
    ap.add_argument("--plain-penalty", type=float, default=0.03)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    rows = load_table(a.coco, a.groups)
    n = len(rows)
    groups = np.array([r["group"] for r in rows])
    plain = np.array([r["plain"] for r in rows])
    y = np.array([f"{r['classes'][0] if r['classes'] else 'none'}|{'P' if r['plain'] else 'N'}" for r in rows])

    S = None
    if a.features:
        z = np.load(a.features, allow_pickle=True)
        order = {f: i for i, f in enumerate(z["files"])}
        idx = np.array([order[r["file"]] for r in rows])
        F, Ff = z["F"][idx], z["Ff"][idx]
        S = np.maximum(F @ F.T, F @ Ff.T); S = np.maximum(S, S.T); np.fill_diagonal(S, -1)
    else:
        print("WARNING: no --features given, leakage purge skipped")

    for seed in a.seeds:
        allidx = np.arange(n)
        rest, test = carve(allidx, y, groups, 7, seed)        # ~14% test
        train, val = carve(rest, y, groups, 6, seed)          # ~14% valid
        split = np.empty(n, dtype=object)
        split[train], split[val], split[test] = "train", "valid", "test"

        for g in np.unique(groups):                            # grouping sanity check
            assert len(set(split[groups == g])) == 1, f"group {g} spans splits"
        report(rows, split, f"seed {seed}: after group-stratified split")

        dropped = []
        if S is not None:
            dropped = purge(split, S, plain, a.purge_thresh, a.plain_penalty)
            print(f"leakage purge (similarity >= {a.purge_thresh}, +{a.plain_penalty} for plain pairs): "
                  f"dropped {len(dropped)} images "
                  f"({Counter(split[dropped]).most_common()})")
            final = split.copy(); final[dropped] = "dropped"
            report(rows, final, f"seed {seed}: final")
        else:
            final = split

        with open(out / f"split_seed{seed}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["file", "split", "group_id", "plain_bg", "classes"])
            for r, sp in zip(rows, final):
                if sp != "dropped":
                    w.writerow([r["file"], sp, r["group"], r["plain"], "|".join(r["classes"])])
        with open(out / f"dropped_seed{seed}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["file", "was_in"])
            for i in dropped: w.writerow([rows[i]["file"], split[i]])
    print(f"\nSaved splits to {out}")


if __name__ == "__main__":
    main()