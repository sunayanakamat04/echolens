"""Train the final MobileNetV2 on all 2000 ESC-50 clips (for the demo).

Same recipe as the 5-fold CV runs in src/models/mobilenetv2.py.
There is no test set here, so the reported numbers stay the CV ones.
The accuracy printed at the end is on the TRAINING clips: it only
checks that saving and loading the weights work.

Run:   python -m src.train_final
Test:  python -m src.train_final --quick
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.data.cache_audio import load_cache, SR
from src.models.cnn14 import augment, dev, USE_AMP
from src.models.mobilenetv2 import build

OUT_PT = Path("checkpoints/mnv2_final.pt")
OUT_JSON = Path("results/final_model.json")


def git_commit():
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"])
        return out.decode().strip()
    except Exception:
        return "unknown"


def train(X, y, epochs, bs, lr, mixup):
    idx_all = np.arange(len(X))
    model = build().to(dev)
    head = list(model.fc_audioset.parameters())
    head_ids = {id(p) for p in head}
    backbone = []
    for p in model.parameters():
        if p.requires_grad and id(p) not in head_ids:
            backbone.append(p)
    groups = [{"params": backbone, "lr": lr},
              {"params": head, "lr": lr * 10}]
    opt = torch.optim.AdamW(groups, weight_decay=1e-2)
    steps = epochs * int(np.ceil(len(idx_all) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[lr, lr * 10], total_steps=steps,
        pct_start=0.15)
    scaler = torch.amp.GradScaler(dev, enabled=USE_AMP)
    yg = torch.from_numpy(y).long().to(dev)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(idx_all)
        total = 0.0
        te0 = time.time()
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            xb = torch.from_numpy(X[idx]).to(dev)
            w = augment(xb)
            yb = yg[torch.from_numpy(idx).to(dev)]
            with torch.autocast(device_type=dev,
                                dtype=torch.float16,
                                enabled=USE_AMP):
                if mixup > 0:
                    lam = float(np.random.beta(mixup, mixup))
                    p2 = torch.randperm(len(idx), device=dev)
                    out = model(lam * w + (1 - lam) * w[p2])
                    l1 = F.cross_entropy(out, yb,
                                         label_smoothing=0.1)
                    l2 = F.cross_entropy(out, yb[p2],
                                         label_smoothing=0.1)
                    loss = lam * l1 + (1 - lam) * l2
                else:
                    out = model(w)
                    loss = F.cross_entropy(out, yb,
                                           label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(idx)
        show = ep < 2 or (ep + 1) % 5 == 0 or ep + 1 == epochs
        if show:
            print("  epoch %d/%d train_loss=%.3f (%.1fs/epoch, %.0fs)"
                  % (ep + 1, epochs, total / len(idx_all),
                     time.time() - te0, time.time() - t0))
    return model, time.time() - t0


def check_saved(X, y):
    """Reload the saved file into a fresh model, score train clips."""
    model = build(pretrained=False)
    sd = torch.load(OUT_PT, map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    model = model.to(dev).eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(X), 32):
            w = torch.from_numpy(X[i:i + 32]).to(dev)
            with torch.autocast(device_type=dev,
                                dtype=torch.float16,
                                enabled=USE_AMP):
                out = model(w)
            pred = out.float().argmax(1).cpu().numpy()
            correct += int((pred == y[i:i + 32]).sum())
    return 100.0 * correct / len(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--mixup", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true",
                    help="2 epochs, 200 clips, nothing saved")
    a = ap.parse_args()

    np.random.seed(a.seed)
    torch.manual_seed(a.seed)

    X, y, fold, classes = load_cache()
    classes = list(classes)
    print("clips:", len(X), " classes:", len(classes), " device:", dev)

    if a.quick:
        sel = np.random.permutation(len(X))[:200]
        X, y = X[sel], y[sel]
        a.epochs = 2
        print("QUICK MODE: 200 clips, 2 epochs, nothing saved")

    model, train_s = train(X, y, a.epochs, a.bs, a.lr, a.mixup)

    if a.quick:
        print("quick run finished in %.0f s" % train_s)
        return

    OUT_PT.parent.mkdir(exist_ok=True)
    sd = {k: v.detach().float().cpu()
          for k, v in model.state_dict().items()}
    torch.save(sd, OUT_PT)
    size_mb = OUT_PT.stat().st_size / 1e6
    print("saved %s (%.1f MB)" % (OUT_PT, size_mb))

    del model
    if dev == "cuda":
        torch.cuda.empty_cache()

    acc = check_saved(X, y)
    print("reload check: TRAIN-set accuracy %.1f%% "
          "(not a test result)" % acc)

    meta = {
        "model": "PANNs MobileNetV2, fine-tuned on all 2000 clips",
        "weights_file": str(OUT_PT).replace("\\", "/"),
        "classes": classes,
        "sample_rate": SR,
        "clip_seconds": 5,
        "epochs": a.epochs,
        "batch_size": a.bs,
        "lr_backbone": a.lr,
        "mixup": a.mixup,
        "seed": a.seed,
        "train_time_s": round(train_s, 1),
        "size_mb": round(size_mb, 2),
        "reload_check_train_acc": round(acc, 2),
        "commit": git_commit(),
        "note": ("No held-out test set. Use the 5-fold CV "
                 "results (results/mobilenetv2.json) as the "
                 "performance estimate."),
    }
    OUT_JSON.parent.mkdir(exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print("saved", OUT_JSON)


if __name__ == "__main__":
    main()