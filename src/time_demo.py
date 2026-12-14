import json
import sys
import time

sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import torch

from src.demo_app import load_clip
from src.models.mobilenetv2 import build

meta = json.load(open("results/final_model.json", encoding="utf-8"))
classes = meta["classes"]
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = build(n_classes=len(classes), pretrained=False)
state = torch.load(meta["weights_file"], map_location="cpu",
                   weights_only=True)
model.load_state_dict(state, strict=True)
model.to(dev).eval()

d = pd.read_csv("data/ESC-50/meta/esc50.csv")
files = d.filename.iloc[::100].tolist()
print("device:", dev, "| torch", torch.__version__)
print("clips:", len(files))


def run(f):
    t0 = time.perf_counter()
    wave = load_clip("data/ESC-50/audio/" + f, 32000, 5)
    t1 = time.perf_counter()
    with torch.inference_mode():
        with torch.autocast(dev, dtype=torch.float16,
                            enabled=(dev == "cuda")):
            out = model(wave.unsqueeze(0).to(dev))
        out[0].float().softmax(0).cpu()
    t2 = time.perf_counter()
    return (t1 - t0) * 1000, (t2 - t0) * 1000


for f in files[:10]:
    run(f)

load_ms, tot_ms = [], []
for rep in range(5):
    for f in files:
        a, b = run(f)
        load_ms.append(a)
        tot_ms.append(b)

tot = np.array(tot_ms)
print("runs:", len(tot))
print("file read + resample median ms:",
      round(float(np.median(load_ms)), 1))
print("total median ms:", round(float(np.median(tot)), 1))
print("total p95 ms:", round(float(np.percentile(tot, 95)), 1))
print("total max ms:", round(float(tot.max()), 1))