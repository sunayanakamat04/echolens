"""Compare all models with figures and a markdown table.

Reads results/*.json and results/latency.json. Trains nothing.
Run:  python -m src.compare_models
"""
import json
import traceback
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"

MODELS = [
    ("mfcc_svm", "MFCC+SVM"),
    ("cnn_small", "SmallCNN"),
    ("cnn_light", "LightCNN"),
    ("mobilenetv2", "MobileNetV2"),
    ("cnn14", "CNN14"),
    ("clap_zeroshot", "CLAP zero-shot"),
    ("clap_linear", "CLAP + linear"),
    ("ens_cnn14_mobilenetv2", "Ens CNN14+MNv2"),
    ("ens_mobilenetv2_clap_linear", "Ens MNv2+CLAP"),
]

# possible names of each model inside latency.json
LAT_KEYS = {
    "mfcc_svm": ["mfcc_svm"],
    "cnn_small": ["cnn_small", "smallcnn"],
    "cnn_light": ["cnn_light", "lightcnn"],
    "mobilenetv2": ["mobilenetv2"],
    "cnn14": ["cnn14"],
    "clap_zeroshot": ["clap_zeroshot", "clap_linear", "clap"],
    "clap_linear": ["clap_linear", "clap_zeroshot", "clap"],
}

# ensembles: latency/size/params = sum of parts (an estimate)
PARTS = {
    "ens_cnn14_mobilenetv2": ["cnn14", "mobilenetv2"],
    "ens_mobilenetv2_clap_linear": ["mobilenetv2", "clap_linear"],
}

KPI_ACC = 87.0
KPI_F1 = 85.0
KPI_RECALL = 75.0
KPI_MS = 50.0


# ------------------------------------------------------------ helpers
def load_json(path):
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def num(v):
    """Return a float, or None if v is missing or not a number."""
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        vals = [x for x in v if isinstance(x, (int, float))]
        if vals:
            return float(np.mean(vals))
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def fmt(v, nd=1):
    if v is None:
        return "n/a"
    return ("%." + str(nd) + "f") % v


def passfail(cond):
    if cond is None:
        return "n/a"
    if cond:
        return "PASS"
    return "FAIL"


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved figures/" + name)


def get_ms(entry, dev):
    try:
        return num(entry[dev]["from_file"]["median_ms"])
    except (KeyError, TypeError):
        return None


def lat_single(lat, key):
    for cand in LAT_KEYS.get(key, [key]):
        if cand in lat and isinstance(lat[cand], dict):
            e = lat[cand]
            return {
                "params": num(e.get("params_m")),
                "size": num(e.get("size_mb")),
                "cpu": get_ms(e, "cpu"),
                "gpu": get_ms(e, "gpu"),
            }
    return None


def lat_for(lat, key):
    empty = {"params": None, "size": None, "cpu": None, "gpu": None}
    if key in PARTS:
        parts = [lat_single(lat, k) for k in PARTS[key]]
        out = {}
        for field in empty:
            vals = []
            for p in parts:
                vals.append(p[field] if p else None)
            if any(v is None for v in vals):
                out[field] = None
            else:
                out[field] = float(sum(vals))
        return out
    got = lat_single(lat, key)
    if got:
        return got
    return empty


def build_info(key, label, lat):
    r = load_json(RES / (key + ".json"))
    if r is None:
        print("missing results/%s.json -> skipped" % key)
        return None
    acc_raw = num(r.get("acc"))
    scale = 1.0
    if acc_raw is not None and acc_raw <= 1.0:
        scale = 100.0

    def pct(v):
        v = num(v)
        if v is None:
            return None
        return v * scale

    d = {"key": key, "label": label}
    d["acc"] = pct(r.get("acc"))
    d["f1"] = pct(r.get("macro_f1"))
    ams = r.get("acc_mean_std")
    if ams and len(ams) > 1:
        d["acc_std"] = pct(ams[1])
    else:
        d["acc_std"] = 0.0

    pcr = r.get("per_class_recall") or {}
    names = list(pcr.keys())
    if names:
        vals = np.array([float(pcr[n]) for n in names]) * scale
    else:
        vals = np.array([])
    d["recalls"] = vals
    if len(vals):
        i = int(np.argmin(vals))
        d["minrec"] = float(vals[i])
        d["minrec_cls"] = names[i]
        d["n_below"] = int((vals < KPI_RECALL).sum())
    else:
        d["minrec"] = pct(r.get("min_recall"))
        d["minrec_cls"] = ""
        d["n_below"] = r.get("n_classes_below_75")

    L = lat_for(lat, key)
    pm = num(r.get("params_m"))
    d["params"] = pm if pm else L["params"]
    d["size"] = L["size"]
    d["cpu"] = L["cpu"]
    d["gpu"] = L["gpu"]
    d["train_s"] = num(r.get("train_time_s_per_fold"))
    d["gpu_mem"] = num(r.get("peak_gpu_mem_mb_per_fold"))
    cm = r.get("confusion_matrix")
    if cm:
        d["cm"] = np.array(cm, dtype=float)
    else:
        d["cm"] = None
    return d


def colors(n):
    cmap = plt.get_cmap("tab10")
    return [cmap(i % 10) for i in range(n)]


# ------------------------------------------------------------ figures
def fig_acc_f1(infos):
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(infos))
    w = 0.38
    acc = [d["acc"] or 0 for d in infos]
    f1 = [d["f1"] or 0 for d in infos]
    err = [d["acc_std"] or 0 for d in infos]
    b1 = ax.bar(x - w / 2, acc, w, yerr=err, capsize=3,
                label="Accuracy (+/- fold std)")
    b2 = ax.bar(x + w / 2, f1, w, label="Macro-F1")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6,
                "%.1f" % b.get_height(), ha="center", va="bottom",
                fontsize=7)
    ax.axhline(KPI_ACC, ls="--", c="tab:red", lw=1,
               label="Accuracy KPI (87)")
    ax.axhline(KPI_F1, ls=":", c="tab:green", lw=1,
               label="Macro-F1 KPI (85)")
    ax.set_xticks(x)
    ax.set_xticklabels([d["label"] for d in infos],
                       rotation=25, ha="right")
    ax.set_ylim(40, 102)
    ax.set_ylabel("%")
    ax.set_title("Accuracy and macro-F1 (5-fold CV, ESC-50)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, "cmp_acc_f1.png")


def fig_min_recall(infos):
    items = [d for d in infos if d["minrec"] is not None]
    items = sorted(items, key=lambda d: d["minrec"])
    fig, ax = plt.subplots(figsize=(9, 5))
    cols = []
    for d in items:
        ok = d["minrec"] >= KPI_RECALL
        cols.append("tab:green" if ok else "tab:red")
    y = np.arange(len(items))
    ax.barh(y, [d["minrec"] for d in items], color=cols)
    for i, d in enumerate(items):
        txt = "%.1f%%  (%s)" % (d["minrec"], d["minrec_cls"])
        ax.text(d["minrec"] + 1, i, txt, va="center", fontsize=8)
    ax.axvline(KPI_RECALL, ls="--", c="k", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([d["label"] for d in items])
    ax.set_xlim(0, 125)
    ax.set_xlabel("Recall of the worst class (%)")
    ax.set_title("Worst-class recall (KPI: every class >= 75%)")
    fig.tight_layout()
    save(fig, "cmp_min_recall.png")


def fig_recall_box(infos):
    items = [d for d in infos if len(d["recalls"])]
    fig, ax = plt.subplots(figsize=(11, 5))
    data = [d["recalls"] for d in items]
    ax.boxplot(data, showfliers=False)
    rng = np.random.RandomState(0)
    for i, vals in enumerate(data):
        jitter = rng.uniform(-0.15, 0.15, size=len(vals))
        xs = np.full(len(vals), i + 1) + jitter
        ax.scatter(xs, vals, s=8, alpha=0.5)
    ax.axhline(KPI_RECALL, ls="--", c="tab:red", lw=1,
               label="KPI: 75% per class")
    ax.set_xticks(range(1, len(items) + 1))
    ax.set_xticklabels([d["label"] for d in items],
                       rotation=25, ha="right")
    ax.set_ylabel("Per-class recall (%)")
    ax.set_title("Spread of per-class recall "
                 "(each dot = one of 50 classes)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, "cmp_recall_box.png")


def label_offset(lab):
    low = lab.lower()
    if "clap + linear" in low:
        return (4, -22), "center"
    if low.startswith("ens") and "clap" in low:
        return (6, 8), "left"
    if low.startswith("ens"):
        return (0, -18), "center"
    return (5, 5), "left"


def fig_acc_vs_latency(infos):
    fig, ax = plt.subplots(figsize=(10, 6))
    cols = colors(len(infos))
    first_cpu = True
    first_gpu = True
    for d, c in zip(infos, cols):
        if d["acc"] is None:
            continue
        if d["cpu"] is not None:
            lab = "CPU (filled)" if first_cpu else None
            ax.scatter(d["cpu"], d["acc"], s=70, color=c,
                       edgecolor="k", label=lab)
            first_cpu = False
            off, ha = label_offset(d["label"])
            arrow = None
            if off[1] < -10:
                arrow = dict(arrowstyle="-", lw=0.6,
                             color="0.4")
            ax.annotate(d["label"], (d["cpu"], d["acc"]),
                        xytext=off, textcoords="offset points",
                        fontsize=8, ha=ha, arrowprops=arrow)
        if d["gpu"] is not None:
            lab = "GPU (hollow)" if first_gpu else None
            ax.scatter(d["gpu"], d["acc"], s=70, facecolor="none",
                       edgecolor=c, linewidth=2, label=lab)
            first_gpu = False
        if d["cpu"] is not None and d["gpu"] is not None:
            ax.plot([d["gpu"], d["cpu"]], [d["acc"], d["acc"]],
                    color=c, lw=0.8, alpha=0.5)
    ax.axvline(KPI_MS, ls="--", c="tab:red", lw=1,
               label="Latency KPI (50 ms)")
    ax.axhline(KPI_ACC, ls=":", c="tab:green", lw=1,
               label="Accuracy KPI (87%)")
    ax.set_xscale("log")
    ax.set_xlabel("End-to-end latency per clip, batch 1 "
                  "(ms, log scale)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy vs latency (top-left corner is best)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, "cmp_acc_vs_latency.png")


def bar_panel(ax, infos, field, title, log=False, unit=""):
    items = [d for d in infos if d[field] is not None]
    if not items:
        ax.text(0.5, 0.5, "no data", ha="center", va="center")
        ax.set_title(title)
        return
    y = np.arange(len(items))
    vals = [d[field] for d in items]
    ax.barh(y, vals, color=colors(len(items)))
    for i, v in enumerate(vals):
        ax.text(v, i, " %.1f%s" % (v, unit), va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([d["label"] for d in items], fontsize=8)
    if log:
        ax.set_xscale("log")
        ax.set_xlim(right=max(vals) * 5)
    else:
        ax.set_xlim(right=max(vals) * 1.3)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=10)


def fig_size_time(infos):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    bar_panel(axes[0], infos, "size", "Model size (MB, log)", log=True)
    bar_panel(axes[1], infos, "train_s",
              "Training time per fold (s)", unit=" s")
    bar_panel(axes[2], infos, "gpu_mem",
              "Peak GPU memory in training (MB)", unit=" MB")
    fig.suptitle("Cost of each model (no bar = not fine-tuned "
                 "or not measured)", fontsize=10)
    fig.tight_layout()
    save(fig, "cmp_size_time.png")


def fig_cm_top2(infos):
    cands = []
    for d in infos:
        if d["cm"] is None:
            continue
        if d["key"].startswith("ens_"):
            continue
        cands.append(d)
    cands = sorted(cands, key=lambda d: -(d["acc"] or 0))[:2]
    if not cands:
        print("cm_top2 skipped: no confusion matrices")
        return
    fig, axes = plt.subplots(1, len(cands),
                             figsize=(7 * len(cands), 6.5))
    if len(cands) == 1:
        axes = [axes]
    for ax, d in zip(axes, cands):
        cm = d["cm"]
        rows = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        norm = cm / rows
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_title("%s  (acc %.1f%%)" % (d["label"], d["acc"]))
        ax.set_xlabel("Predicted class index")
        ax.set_ylabel("True class index")
        ticks = list(range(0, norm.shape[0], 5))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Confusion matrices of the two most accurate "
                 "single models (row-normalised)")
    fig.tight_layout()
    save(fig, "cmp_cm_top2.png")


def inv_log_score(vals):
    lv = np.log(np.array(vals, dtype=float))
    span = lv.max() - lv.min()
    if span < 1e-9:
        return np.ones_like(lv)
    return 0.05 + 0.95 * (1.0 - (lv - lv.min()) / span)


def fig_radar(infos):
    need = ("acc", "f1", "minrec", "cpu", "size")
    cand = []
    for d in infos:
        if d["key"].startswith("ens_"):
            continue
        if all(d[k] is not None for k in need):
            cand.append(d)
    if len(cand) < 3:
        names = ", ".join(d["key"] for d in cand)
        print("radar skipped: only %d models have full data (%s)"
              % (len(cand), names))
        return
    speed = inv_log_score([d["cpu"] for d in cand])
    small = inv_log_score([d["size"] for d in cand])
    axis_names = ["Accuracy", "Macro-F1", "Worst-class recall",
                  "Speed (CPU)", "Small size"]
    n = len(axis_names)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    closed = np.concatenate([angles, angles[:1]])
    fig, ax = plt.subplots(figsize=(8, 8),
                           subplot_kw={"polar": True})
    cols = colors(len(cand))
    for i, d in enumerate(cand):
        vals = np.array([d["acc"] / 100.0, d["f1"] / 100.0,
                         d["minrec"] / 100.0, speed[i], small[i]])
        loop = np.concatenate([vals, vals[:1]])
        ax.plot(closed, loop, color=cols[i], lw=2, label=d["label"])
        ax.fill(closed, loop, color=cols[i], alpha=0.08)
    ax.set_xticks(angles)
    ax.set_xticklabels(axis_names)
    ax.tick_params(axis="x", pad=16)
    ax.set_ylim(0, 1)
    ax.set_title("Overall trade-off (outer edge = better; "
                 "speed and size are log-scaled)", pad=34)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1),
              fontsize=8)
    fig.tight_layout()
    save(fig, "cmp_radar.png")


# ------------------------------------------------------------ table
def write_table(infos):
    lines = []
    head = ["Model", "Accuracy (%)", "Macro-F1 (%)",
            "Worst class (recall %)", "Classes <75%", "Params (M)",
            "Size (MB)", "CPU ms", "GPU ms", "Train s/fold"]
    lines.append("| " + " | ".join(head) + " |")
    lines.append("|" + "---|" * len(head))
    for d in infos:
        if d["acc"] is None:
            acc = "n/a"
        else:
            acc = "%.1f +/- %.1f" % (d["acc"], d["acc_std"] or 0)
        if d["minrec"] is None:
            worst = "n/a"
        else:
            worst = "%.1f (%s)" % (d["minrec"], d["minrec_cls"])
        if d["n_below"] is None:
            below = "n/a"
        else:
            below = str(d["n_below"])
        cells = [d["label"], acc, fmt(d["f1"]), worst, below,
                 fmt(d["params"], 2), fmt(d["size"], 1),
                 fmt(d["cpu"]), fmt(d["gpu"]), fmt(d["train_s"], 0)]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("KPI check (accuracy >= 87, macro-F1 >= 85, "
                 "every class recall >= 75, latency <= 50 ms "
                 "per clip end to end, batch 1):")
    lines.append("")
    head2 = ["Model", "Acc", "F1", "Per-class recall",
             "Latency CPU", "Latency GPU"]
    lines.append("| " + " | ".join(head2) + " |")
    lines.append("|" + "---|" * len(head2))
    for d in infos:
        a = None
        if d["acc"] is not None:
            a = d["acc"] >= KPI_ACC
        f = None
        if d["f1"] is not None:
            f = d["f1"] >= KPI_F1
        r = None
        if d["minrec"] is not None:
            r = d["minrec"] >= KPI_RECALL
        c = None
        if d["cpu"] is not None:
            c = d["cpu"] <= KPI_MS
        g = None
        if d["gpu"] is not None:
            g = d["gpu"] <= KPI_MS
        cells = [d["label"], passfail(a), passfail(f),
                 passfail(r), passfail(c), passfail(g)]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Ensemble latency, size and params are sums of "
                 "the parts (estimates, not measured).")
    lines.append("Latency is the median of from_file runs; "
                 "it varies between sessions.")
    text = "\n".join(lines) + "\n"
    RES.mkdir(exist_ok=True)
    out = RES / "comparison_table.md"
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text)
    print("saved results/comparison_table.md")
    print()
    print(text)


# ------------------------------------------------------------ main
def main():
    lat = load_json(RES / "latency.json") or {}
    keys = [k for k in lat.keys() if not k.startswith("_")]
    print("latency.json keys:", keys)
    infos = []
    for key, label in MODELS:
        d = build_info(key, label, lat)
        if d is not None:
            infos.append(d)
    if not infos:
        print("no result files found")
        return
    steps = (fig_acc_f1, fig_min_recall, fig_recall_box,
             fig_acc_vs_latency, fig_size_time, fig_cm_top2,
             fig_radar)
    for fn in steps:
        try:
            fn(infos)
        except Exception:
            print("FAILED:", fn.__name__)
            traceback.print_exc()
    write_table(infos)


if __name__ == "__main__":
    main()