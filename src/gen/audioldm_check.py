"""Check that AudioLDM installs, downloads, fits in GPU memory, and makes sound.

Writes 2 helicopter clips to gen_audio\ (wav files are git-ignored).
This does not use ESC-50 at all.

Usage:
  python -m src.gen.audioldm_check
  python -m src.gen.audioldm_check --model cvssp/audioldm-s-full-v2 --steps 30
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "gen_audio"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cvssp/audioldm-s-full-v2")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--secs", type=float, default=5.0)
    ap.add_argument("--prompt", default="a helicopter flying, rotor blades chopping the air")
    ap.add_argument("--neg", default="low quality, music, speech")
    ap.add_argument("--n", type=int, default=2)
    a = ap.parse_args()

    import diffusers
    import transformers
    from diffusers import AudioLDMPipeline
    print("torch", torch.__version__, "| diffusers", diffusers.__version__,
          "| transformers", transformers.__version__)

    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32
    print(f"loading {a.model} (first time downloads it)...")
    t0 = time.time()
    pipe = AudioLDMPipeline.from_pretrained(a.model, torch_dtype=dtype)
    print(f"loaded in {time.time() - t0:.0f}s")

    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
        pipe = pipe.to("cuda")

    OUT.mkdir(exist_ok=True)
    sr = 16000
    for i in range(a.n):
        gen = torch.Generator("cuda" if use_cuda else "cpu").manual_seed(i)
        t0 = time.time()
        res = pipe(a.prompt, negative_prompt=a.neg, num_inference_steps=a.steps,
                   audio_length_in_s=a.secs, generator=gen)
        dt = time.time() - t0
        audio = np.asarray(res.audios[0], dtype=np.float32)
        peak = float(np.abs(audio).max())
        wav = (audio / max(peak, 1e-6) * 0.9 * 32767).astype(np.int16)
        f = OUT / f"heli_{i}.wav"
        wavfile.write(f, sr, wav)
        print(f"clip {i}: {len(audio) / sr:.2f}s of audio, {dt:.1f}s to generate, "
              f"raw peak {peak:.3f}, saved {f}")

    if use_cuda:
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    main()