"""Class-conditional VAE on log-mel spectrograms (generative component, step 1).

- Features: 32 kHz, 64 mels, hop 320 -> 64 x 496 log-mel (dB, per-clip 80 dB floor,
  then global standardisation using TRAINING folds only).
- Trains only on folds != --test_fold (no leakage).
- Saves a checkpoint, and a figure of real vs generated spectrograms for weak classes.
- No test-fold data is used here at all.

v2: fixes NaN loss (lower lr, clamped logvar, zero-init logvar layer, non-finite guard).

Usage:
  python -m src.gen.cvae --epochs 3            (smoke test)
  python -m src.gen.cvae --test_fold 1         (full run)
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from src.data.cache_audio import load_cache, SR

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache"
CKPT = ROOT / "checkpoints"
FIG = ROOT / "figures"

N_MELS, N_FRAMES, HOP, NFFT = 64, 496, 320, 1024
WEAK = ["helicopter", "washing_machine", "wind", "airplane", "engine"]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- features
def compute_logmel(X, batch=50):
    """fp32 log-mel in dB with a per-clip floor (max-80 dB). Batch independent."""
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=SR, n_fft=NFFT, hop_length=HOP, n_mels=N_MELS,
        f_min=50, f_max=14000, power=2.0).to(dev)
    out = np.empty((len(X), N_MELS, N_FRAMES), np.float32)
    with torch.no_grad():
        for i in range(0, len(X), batch):
            w = torch.from_numpy(np.asarray(X[i:i + batch])).float().to(dev)
            m = mel(w)
            db = 10.0 * torch.log10(m.clamp_min(1e-10))
            db = torch.maximum(db, db.amax(dim=(1, 2), keepdim=True) - 80.0)
            out[i:i + batch] = db[:, :, :N_FRAMES].cpu().numpy()
    return out


def get_feats(X):
    f = CACHE / "gen_logmel.npy"
    if f.exists():
        a = np.load(f)
        if a.shape == (len(X), N_MELS, N_FRAMES):
            return a
    print("computing log-mels for all clips (one time)...")
    a = compute_logmel(X)
    CACHE.mkdir(exist_ok=True)
    np.save(f, a)
    return a


# ------------------------------------------------------------------- model
class CVAE(nn.Module):
    def __init__(self, n_classes=50, zdim=128, emb=32):
        super().__init__()
        self.zdim = zdim
        self.emb = nn.Embedding(n_classes, emb)
        ch = [1, 32, 64, 128, 256]
        enc = []
        for i in range(4):
            enc += [nn.Conv2d(ch[i], ch[i + 1], 4, 2, 1),
                    nn.BatchNorm2d(ch[i + 1]), nn.LeakyReLU(0.2)]
        self.enc = nn.Sequential(*enc)
        self.flat = 256 * 4 * 31                      # 64x496 -> 4x31 after 4 stride-2 convs
        self.fc_mu = nn.Linear(self.flat + emb, zdim)
        self.fc_lv = nn.Linear(self.flat + emb, zdim)
        nn.init.zeros_(self.fc_lv.weight)             # start with logvar = 0 (unit variance)
        nn.init.zeros_(self.fc_lv.bias)
        self.fc_dec = nn.Linear(zdim + emb, self.flat)
        dch = [256, 128, 64, 32]
        dec = []
        for i in range(3):
            dec += [nn.ConvTranspose2d(dch[i], dch[i + 1], 4, 2, 1),
                    nn.BatchNorm2d(dch[i + 1]), nn.ReLU()]
        dec += [nn.ConvTranspose2d(32, 1, 4, 2, 1)]
        self.dec = nn.Sequential(*dec)

    def encode(self, x, y):
        h = torch.cat([self.enc(x).flatten(1), self.emb(y)], 1)
        return self.fc_mu(h), self.fc_lv(h).clamp(-8.0, 4.0)

    def decode(self, z, y):
        h = self.fc_dec(torch.cat([z, self.emb(y)], 1)).view(-1, 256, 4, 31)
        return self.dec(h)

    def forward(self, x, y):
        mu, lv = self.encode(x, y)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        return self.decode(z, y), mu, lv

    @torch.no_grad()
    def sample(self, y, temp=1.0):
        z = torch.randn(len(y), self.zdim, device=y.device) * temp
        return self.decode(z, y)


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_fold", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--beta", type=float, default=0.25, help="KL weight")
    ap.add_argument("--zdim", type=int, default=128)
    ap.add_argument("--name", default="cvae")
    a = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)

    X, y, fold, classes = load_cache()
    assert SR == 32000
    classes = [str(c) for c in classes]
    feats = get_feats(X)
    del X
    print("features finite:", bool(np.isfinite(feats).all()))

    tr = fold != a.test_fold
    print(f"train clips: {tr.sum()} (folds != {a.test_fold}); test fold {a.test_fold} is NOT used")
    xtr = torch.from_numpy(feats[tr]).to(dev)
    ytr = torch.from_numpy(np.asarray(y)[tr]).long().to(dev)
    mean, std = xtr.mean().item(), xtr.std().item()
    xtr = ((xtr - mean) / std).unsqueeze(1)
    n = len(xtr)
    print(f"feature mean {mean:.2f} dB, std {std:.2f} dB, shape {tuple(xtr.shape)}")

    # reference: how well does just the class-mean spectrogram do?
    cm = torch.zeros(len(classes), 1, N_MELS, N_FRAMES, device=dev)
    for c in range(len(classes)):
        if (ytr == c).any():
            cm[c] = xtr[ytr == c].mean(0)
    base = F.mse_loss(cm[ytr], xtr).item()
    print(f"reference: class-mean spectrogram MSE per pixel = {base:.4f}")

    model = CVAE(len(classes), a.zdim).to(dev)
    print(f"cVAE params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    npix = N_MELS * N_FRAMES

    t0 = time.time()
    skipped = 0
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(n, device=dev)
        beta = a.beta * min(1.0, ep / 20)             # KL warm-up over 20 epochs
        s_mse = s_kl = 0.0
        steps = 0
        for i in range(0, n - a.bs + 1, a.bs):
            idx = perm[i:i + a.bs]
            xb, yb = xtr[idx], ytr[idx]
            xb = torch.roll(xb, int(np.random.randint(0, N_FRAMES)), dims=3)  # time shift
            xr, mu, lv = model(xb, yb)
            sse = ((xr - xb) ** 2).sum((1, 2, 3)).mean()
            kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()
            loss = sse + beta * kl
            if not torch.isfinite(loss):
                print(f"\nNON-FINITE LOSS at epoch {ep}, step {steps}: "
                      f"sse={sse.item()} kl={kl.item()} "
                      f"|mu|max={mu.abs().max().item():.2f} lv range=({lv.min().item():.2f},{lv.max().item():.2f})")
                sys.exit(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            if not torch.isfinite(gn):
                skipped += 1
                continue
            opt.step()
            s_mse += sse.item() / npix
            s_kl += kl.item()
            steps += 1
        sched.step()
        if ep == 1 or ep % 10 == 0 or ep == a.epochs:
            print(f"ep {ep:3d}  recon MSE/pixel {s_mse / max(steps, 1):.4f}  KL/sample {s_kl / max(steps, 1):7.1f} nats"
                  f"  beta {beta:.3f}  skipped {skipped}  {time.time() - t0:5.0f}s")

    # ---- final checks (training data only)
    model.eval()
    with torch.no_grad():
        errs = []
        for i in range(0, n, 100):
            xb, yb = xtr[i:i + 100], ytr[i:i + 100]
            mu, _ = model.encode(xb, yb)
            errs.append(F.mse_loss(model.decode(mu, yb), xb, reduction="sum").item())
        rec = sum(errs) / (n * npix)
    print(f"\nreconstruction MSE/pixel (using mu, train data) = {rec:.4f}   "
          f"(class-mean reference {base:.4f})")

    print("\ndiversity of generated samples (mean per-pixel std; real vs generated):")
    for c in WEAK:
        if c not in classes:
            continue
        ci = classes.index(c)
        g = model.sample(torch.full((32,), ci, device=dev, dtype=torch.long))
        real = xtr[ytr == ci]
        print(f"  {c:16s} real {real.std(0).mean().item():.3f}   generated {g.std(0).mean().item():.3f}")

    # ---- save checkpoint
    CKPT.mkdir(exist_ok=True)
    ck = CKPT / f"{a.name}_fold{a.test_fold}.pt"
    torch.save({"model": model.state_dict(), "mean": mean, "std": std,
                "classes": classes, "test_fold": a.test_fold, "args": vars(a)}, ck)
    print("saved", ck)

    # ---- figure: 2 real training clips vs 2 generated, for weak classes
    rows = [c for c in WEAK if c in classes]
    fig, axs = plt.subplots(len(rows), 4, figsize=(16, 2.6 * len(rows)))
    for r, c in enumerate(rows):
        ci = classes.index(c)
        real = xtr[ytr == ci][:2]
        g = model.sample(torch.full((2,), ci, device=dev, dtype=torch.long))
        for k, (img, tag) in enumerate([(real[0], "real"), (real[1], "real"),
                                        (g[0], "generated"), (g[1], "generated")]):
            ax = axs[r, k]
            ax.imshow((img[0].cpu().numpy() * std + mean), origin="lower", aspect="auto",
                      vmin=mean - 2 * std, vmax=mean + 2 * std, cmap="magma")
            ax.set_title(f"{c} - {tag}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    plt.tight_layout()
    FIG.mkdir(exist_ok=True)
    out = FIG / f"gen_{a.name}_fold{a.test_fold}.png"
    plt.savefig(out, dpi=110)
    plt.close()
    print("saved", out)


if __name__ == "__main__":
    main()