"""Summarise the synthetic-data ablation for MobileNetV2 from saved out-of-fold results.
Reads results/oof_<run>.npz, prints a per-run table and per-setting mean/range,
applies the pre-registered rule, saves figures/synth_ablation.png.
Usage: python -m src.synth_ablation
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "real only": ["mobilenetv2", "mnv2_real_seed1", "mnv2_real_seed2"],
    "real + kept (72)": ["mnv2_synth_kept", "mnv2_kept_seed1", "mnv2_kept_seed2"],
    "real + all (240)": ["mnv2_synth_all"],
}
CLASSES_FOCUS = ["helicopter", "washing_machine", "wind"]


def class_names():
    rows = list(csv.DictReader(open(ROOT / "data" / "ESC-50" / "meta" / "esc50.csv")))
    m = {int(r["target"]): r["category"] for r in rows}
    return [m[i] for i in range(len(m))]


def stats(name, classes):
    f = ROOT / "results" / f"oof_{name}.npz"
    if not f.exists():
        return None
    d = np.load(f)
    pred, y = d["probs"].argmax(1), d["y"]
    rec = np.array([np.mean(pred[y == i] == i) for i in range(len(classes))])
    out = {"acc": 100 * np.mean(pred == y), "min": 100 * rec.min(), "below75": int((rec < 0.75).sum())}
    for c in CLASSES_FOCUS:
        out[c] = 100 * rec[classes.index(c)]
    return out


def main():
    classes = class_names()
    res = {}
    print(f"{'setting':18s} {'run':18s} {'acc':>6s} {'heli':>6s} {'wash':>6s} {'wind':>6s} {'min':>6s} {'<75':>4s}")
    for setting, runs in RUNS.items():
        res[setting] = []
        for r in runs:
            s = stats(r, classes)
            if s is None:
                print(f"{setting:18s} {r:18s} MISSING results/oof_{r}.npz")
                continue
            res[setting].append(s)
            print(f"{setting:18s} {r:18s} {s['acc']:6.2f} {s['helicopter']:6.1f} "
                  f"{s['washing_machine']:6.1f} {s['wind']:6.1f} {s['min']:6.1f} {s['below75']:4d}")

    print("\nper setting: mean [min - max] over seeds   (1 clip of 40 = 2.5 points)")
    for setting, L in res.items():
        if not L:
            continue
        line = f"{setting:18s} n={len(L)} "
        for k in ["acc", "helicopter", "washing_machine", "wind"]:
            v = [s[k] for s in L]
            line += f"| {k[:5]} {np.mean(v):5.1f} [{min(v):5.1f}-{max(v):5.1f}] "
        print(line)

    R, K = res["real only"], res["real + kept (72)"]
    if R and K:
        hr, hk = [s["helicopter"] for s in R], [s["helicopter"] for s in K]
        print("\npre-registered rule: kept helicopter recall above real-only in all / nearly all seeds")
        print(f"  real-only helicopter: {hr}   kept helicopter: {hk}")
        print(f"  mean difference (kept - real): {np.mean(hk) - np.mean(hr):+.1f} points")
        print(f"  every kept run above every real-only run? {min(hk) > max(hr)}")
        wins = sum(k > r for k in hk for r in hr)
        print(f"  kept beats real-only in {wins} of {len(hk) * len(hr)} pairwise comparisons")
        print(f"  ranges overlap? {not (min(hk) > max(hr) or min(hr) > max(hk))}")

    fig, axs = plt.subplots(1, 4, figsize=(15, 4))
    keys = [("acc", "Accuracy %", 87), ("helicopter", "Helicopter recall %", 75),
            ("washing_machine", "Washing machine recall %", 75), ("min", "Min class recall %", 75)]
    colors = {"real only": "tab:blue", "real + kept (72)": "tab:orange", "real + all (240)": "tab:green"}
    for ax, (k, title, line) in zip(axs, keys):
        for xi, (setting, L) in enumerate(res.items()):
            v = [s[k] for s in L]
            if not v:
                continue
            ax.scatter(np.full(len(v), xi) + np.linspace(-0.08, 0.08, len(v)), v, s=60,
                       color=colors[setting], zorder=3)
            ax.hlines(np.mean(v), xi - 0.25, xi + 0.25, color=colors[setting], lw=2)
        ax.axhline(line, color="red", ls="--", lw=1, label=f"KPI {line}%")
        ax.set_xticks(range(len(res)))
        ax.set_xticklabels(["real\nonly", "real+kept\n(72)", "real+all\n(240)"], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    plt.suptitle("MobileNetV2: effect of AudioLDM synthetic training clips (dots = separate seeds, bar = mean)")
    plt.tight_layout()
    out = ROOT / "figures" / "synth_ablation.png"
    plt.savefig(out, dpi=120)
    print("\nsaved", out)


if __name__ == "__main__":
    main()