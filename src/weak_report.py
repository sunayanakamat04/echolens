"""Compare weak-class recall/precision (and per-fold hits) between saved OOF results.
Usage: python -m src.weak_report mobilenetv2 mnv2_synth_all [more names...]
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WEAK = ["helicopter", "washing_machine", "wind", "airplane", "engine"]


def class_names():
    rows = list(csv.DictReader(open(ROOT / "data" / "ESC-50" / "meta" / "esc50.csv")))
    m = {int(r["target"]): r["category"] for r in rows}
    return [m[i] for i in range(len(m))]


def main():
    names = sys.argv[1:]
    if not names:
        raise SystemExit("usage: python -m src.weak_report <result_name> [<result_name> ...]")
    classes = class_names()
    for n in names:
        d = np.load(ROOT / "results" / f"oof_{n}.npz")
        pred = d["probs"].argmax(1)
        y, fold = d["y"], d["fold"]
        print(f"\n== {n}   accuracy {100 * np.mean(pred == y):.2f}%")
        print(f"  {'class':16s} {'recall':>7s} {'prec':>6s} {'predicted':>9s}   correct per fold (of 8)")
        for c in WEAK:
            ci = classes.index(c)
            rec = np.mean(pred[y == ci] == ci)
            npred = int((pred == ci).sum())
            prec = np.mean(y[pred == ci] == ci) if npred else float("nan")
            per = [int(np.sum((pred == ci) & (y == ci) & (fold == k))) for k in range(1, 6)]
            print(f"  {c:16s} {100 * rec:6.1f}% {100 * prec:5.1f}% {npred:9d}   {per}")
        rec_all = np.array([np.mean(pred[y == i] == i) for i in range(len(classes))])
        print(f"  min recall over all 50 classes: {100 * rec_all.min():.1f}% ({classes[int(rec_all.argmin())]}); "
              f"classes below 75%: {int((rec_all < 0.75).sum())}")


if __name__ == "__main__":
    main()