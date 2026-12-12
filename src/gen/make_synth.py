"""Generate synthetic clips for weak classes with AudioLDM, filter with CLAP zero-shot.

- Generation uses text prompts only (no ESC-50 audio) -> one synthetic set is valid for all folds.
- Filter rule (fixed in advance): CLAP top-1 over all 50 class names == intended class
  AND its probability >= --thresh (0.5).
- Real-clip reference: the same filter run on the 40 real clips of each class.
- Outputs:
    cache/synth_32k.npy        float32 (N, 160000) at 32 kHz, peak-normalised to 0.9
    results/synth_meta.json    one record per clip (class, prompt, seed, clap prob, top1, keep)
    gen_audio/<class>/*.wav    for listening (git-ignored)

Usage:
  python -m src.gen.make_synth --per_class 2      (smoke test)
  python -m src.gen.make_synth                    (full, 48 per class)
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from scipy.io import wavfile

from src.data.cache_audio import load_cache, SR

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache"
RES = ROOT / "results"
OUT = ROOT / "gen_audio"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PROMPTS = {
    "helicopter": [
        "a helicopter flying overhead, rotor blades chopping the air",
        "helicopter rotor thumping close by, whop whop whop",
        "the sound of a helicopter hovering",
        "a helicopter passing by and flying away",
    ],
    "washing_machine": [
        "a washing machine running, drum spinning",
        "washing machine washing clothes, water sloshing",
        "washing machine spin cycle humming and vibrating",
        "a laundry machine rumbling steadily",
    ],
    "wind": [
        "strong wind blowing",
        "wind howling outdoors",
        "gusts of wind blowing past a microphone",
        "a steady breeze rustling",
    ],
    "airplane": [
        "an airplane flying overhead, jet engine roar",
        "a passenger jet passing by",
        "a propeller airplane flying",
        "aircraft engine drone heard from inside the cabin",
    ],
    "engine": [
        "a car engine idling",
        "an engine running steadily",
        "a motor engine revving up",
        "a diesel engine running",
    ],
}


# ------------------------------------------------------------------ CLAP
def as_emb(model, out, kind):
    x = out if torch.is_tensor(out) else out.pooler_output
    if x.shape[-1] != model.config.projection_dim:
        x = (model.audio_projection if kind == "audio" else model.text_projection)(x)
    return F.normalize(x, dim=-1)


@torch.no_grad()
def clap_audio(model, proc, wavs32, bs=16):
    embs = []
    for i in range(0, len(wavs32), bs):
        chunk = [torchaudio.functional.resample(
                    torch.as_tensor(np.asarray(w), dtype=torch.float32), SR, 48000).numpy()
                 for w in wavs32[i:i + bs]]
        inp = proc.feature_extractor(chunk, sampling_rate=48000, return_tensors="pt")
        inp = {k: v.to(dev) for k, v in inp.items()}
        embs.append(as_emb(model, model.get_audio_features(**inp), "audio"))
    return torch.cat(embs)


@torch.no_grad()
def clap_text(model, proc, classes):
    texts = [f"This is a sound of {c.replace('_', ' ')}." for c in classes]
    inp = proc.tokenizer(texts, padding=True, return_tensors="pt")
    inp = {k: v.to(dev) for k, v in inp.items()}
    return as_emb(model, model.get_text_features(**inp), "text")


def zero_shot(a_emb, t_emb):
    return F.softmax(100.0 * a_emb @ t_emb.T, dim=-1).cpu().numpy()


# -------------------------------------------------------------- generation
def generate(classes_to_make, per_class, steps, model_name):
    from diffusers import AudioLDMPipeline
    pipe = AudioLDMPipeline.from_pretrained(model_name, dtype=torch.float16 if dev.type == "cuda" else torch.float32)
    pipe = pipe.to(dev)
    pipe.set_progress_bar_config(disable=True)
    wavs, meta = [], []
    t0 = time.time()
    for ci, c in enumerate(classes_to_make):
        for k in range(per_class):
            prompt = PROMPTS[c][k % len(PROMPTS[c])]
            seed = 1000 * ci + k
            g = torch.Generator(dev.type).manual_seed(seed)
            res = pipe(prompt, negative_prompt="low quality, music, speech",
                       num_inference_steps=steps, audio_length_in_s=5.0, generator=g)
            a = torch.from_numpy(np.asarray(res.audios[0], dtype=np.float32))
            a = torchaudio.functional.resample(a, 16000, SR)
            a = a[:5 * SR]
            a = F.pad(a, (0, 5 * SR - len(a)))
            a = a / max(float(a.abs().max()), 1e-6) * 0.9
            wavs.append(a.numpy())
            meta.append({"class": c, "prompt": prompt, "seed": seed})
        print(f"  generated {c}: {per_class} clips  ({time.time() - t0:.0f}s elapsed)")
    del pipe
    torch.cuda.empty_cache()
    return np.stack(wavs), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_class", type=int, default=48)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--thresh", type=float, default=0.5)
    ap.add_argument("--model", default="cvssp/audioldm-s-full-v2")
    ap.add_argument("--classes", nargs="*", default=list(PROMPTS))
    a = ap.parse_args()

    X, y, fold, classes = load_cache()
    classes = [str(c) for c in classes]
    y = np.asarray(y)
    for c in a.classes:
        assert c in classes and c in PROMPTS, c

    print(f"generating {a.per_class} clips for each of {a.classes} ...")
    synth, meta = generate(a.classes, a.per_class, a.steps, a.model)

    print("loading CLAP ...")
    from transformers import ClapModel, ClapProcessor
    cm = ClapModel.from_pretrained("laion/clap-htsat-unfused").to(dev).eval()
    proc = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
    t_emb = clap_text(cm, proc, classes)

    p_syn = zero_shot(clap_audio(cm, proc, synth), t_emb)
    for m, p in zip(meta, p_syn):
        ci = classes.index(m["class"])
        m["prob_target"] = float(p[ci])
        m["top1"] = classes[int(p.argmax())]
        m["keep"] = bool(p.argmax() == ci and p[ci] >= a.thresh)

    # save
    CACHE.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    np.save(CACHE / "synth_32k.npy", synth.astype(np.float32))
    json.dump({"thresh": a.thresh, "steps": a.steps, "model": a.model, "clips": meta},
              open(RES / "synth_meta.json", "w"), indent=1)
    for i, (m, w) in enumerate(zip(meta, synth)):
        d = OUT / m["class"]
        d.mkdir(parents=True, exist_ok=True)
        wavfile.write(d / f"{i:03d}_{'keep' if m['keep'] else 'drop'}.wav", SR,
                      (w * 32767).astype(np.int16))

    # summary, with real-clip reference using the SAME filter
    print(f"\nfilter: CLAP top-1 == intended class and prob >= {a.thresh}")
    print(f"{'class':16s} {'gen':>4s} {'kept':>5s} {'kept%':>6s} {'meanP':>6s} | "
          f"{'real kept%':>10s} {'real meanP':>10s}  CLAP's top guesses for generated clips")
    for c in a.classes:
        ci = classes.index(c)
        mm = [m for m in meta if m["class"] == c]
        kept = sum(m["keep"] for m in mm)
        meanp = np.mean([m["prob_target"] for m in mm])
        ridx = np.where(y == ci)[0]
        pr = zero_shot(clap_audio(cm, proc, [X[i] for i in ridx]), t_emb)
        rkeep = np.mean((pr.argmax(1) == ci) & (pr[:, ci] >= a.thresh))
        top = Counter(m["top1"] for m in mm).most_common(3)
        print(f"{c:16s} {len(mm):4d} {kept:5d} {100 * kept / len(mm):5.0f}% {meanp:6.2f} | "
              f"{100 * rkeep:9.0f}% {pr[:, ci].mean():10.2f}  {top}")
    print("\nsaved cache/synth_32k.npy, results/synth_meta.json, gen_audio/<class>/*.wav")


if __name__ == "__main__":
    main()