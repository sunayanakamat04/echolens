"""EchoLens local demo.  Run: python -m src.demo_app"""
import json
import time
from pathlib import Path

import gradio as gr
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torchaudio.functional import resample

from src.gen.make_synth import (PROMPTS, SR, clap_audio, clap_text,
                                zero_shot)
from src.models.mobilenetv2 import build

ROOT = Path(__file__).resolve().parents[1]
CLAP_NAME = "laion/clap-htsat-unfused"
LDM_NAME = "cvssp/audioldm-s-full-v2"
GEN = {}   # AudioLDM + CLAP, loaded on first use


def load_clip(path, target_sr, seconds):
    """Read any file soundfile can open (wav, mp3, flac, ogg)."""
    if path is None:
        raise gr.Error("Upload or record an audio clip first.")
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception as e:
        raise gr.Error("Could not read this file: %s" % e)
    if data.shape[0] == 0:
        raise gr.Error("The audio clip is empty.")
    mono = data.mean(axis=1)
    wave = torch.from_numpy(np.ascontiguousarray(mono))
    if sr != target_sr:
        wave = resample(wave, sr, target_sr)
    length = int(target_sr * seconds)
    wave = wave[:length]
    return F.pad(wave, (0, length - wave.numel()))


def main():
    meta_path = ROOT / "results" / "final_model.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    classes = meta["classes"]
    labels = [n.replace("_", " ") for n in classes]
    weights = ROOT / meta["weights_file"]
    if not weights.is_file():
        raise SystemExit("Missing demo checkpoint: %s" % weights)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build(n_classes=len(labels), pretrained=False)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    print("Loaded %s on %s: %d classes." % (weights.name, device,
                                            len(labels)))

    def predict_wave(wave):
        batch = wave.unsqueeze(0).to(device)
        use_amp = device == "cuda"
        with torch.inference_mode():
            with torch.autocast(device, dtype=torch.float16,
                                enabled=use_amp):
                logits = model(batch)
            probs = logits[0].float().softmax(dim=0).cpu().tolist()
        return dict(zip(labels, probs))

    def recognize(path):
        t0 = time.perf_counter()
        wave = load_clip(path, meta["sample_rate"], meta["clip_seconds"])
        result = predict_wave(wave)
        if device == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        note = ("Time for this clip (read file + resample + model): "
                "%.0f ms on %s" % (ms, device))
        return result, note

    def load_gen():
        if GEN:
            return GEN
        from diffusers import AudioLDMPipeline
        from transformers import ClapModel, ClapProcessor
        dev = torch.device(device)
        print("Loading AudioLDM and CLAP (first Generate click) ...")
        dt = torch.float16 if device == "cuda" else torch.float32
        pipe = AudioLDMPipeline.from_pretrained(LDM_NAME, dtype=dt)
        pipe = pipe.to(dev)
        pipe.set_progress_bar_config(disable=True)
        clap = ClapModel.from_pretrained(CLAP_NAME).to(dev).eval()
        proc = ClapProcessor.from_pretrained(CLAP_NAME)
        t_emb = clap_text(clap, proc, classes)
        GEN.update(pipe=pipe, clap=clap, proc=proc, t_emb=t_emb, dev=dev)
        print("Generation models ready.")
        return GEN

    def generate(prompt, steps, seed):
        prompt = (prompt or "").strip()
        if not prompt:
            raise gr.Error("Type a sound description first.")
        g = load_gen()
        t0 = time.perf_counter()
        gen = torch.Generator(g["dev"].type).manual_seed(int(seed))
        res = g["pipe"](prompt,
                        negative_prompt="low quality, music, speech",
                        num_inference_steps=int(steps),
                        audio_length_in_s=5.0, generator=gen)
        a = torch.from_numpy(np.asarray(res.audios[0], dtype=np.float32))
        a = resample(a, 16000, SR)
        a = a[:5 * SR]
        a = F.pad(a, (0, 5 * SR - len(a)))
        a = a / max(float(a.abs().max()), 1e-6) * 0.9
        gen_s = time.perf_counter() - t0

        emb = clap_audio(g["clap"], g["proc"], [a.numpy()])
        p_clap = zero_shot(emb, g["t_emb"])[0]
        clap_scores = dict(zip(labels, [float(x) for x in p_clap]))
        mnv2_scores = predict_wave(a)

        top = int(np.argmax(p_clap))
        info = ("Generated in %.1f s. CLAP's best match: **%s** "
                "(probability %.2f). Our filter in the experiments kept "
                "a clip only if CLAP ranked the intended class first "
                "with probability >= 0.5."
                % (gen_s, labels[top], p_clap[top]))
        audio_out = (SR, (a.numpy() * 32767).astype(np.int16))
        return audio_out, clap_scores, mnv2_scores, info

    with gr.Blocks(title="EchoLens") as demo:
        gr.Markdown("# EchoLens\nEnvironmental sound recognition "
                    "(ESC-50, 50 classes) and sound generation.")
        with gr.Tab("Recognize"):
            gr.Markdown(
                "Upload a WAV/MP3. The model (MobileNetV2, trained on all "
                "2000 ESC-50 clips) uses the first 5 seconds and pads "
                "shorter clips with silence. Honest accuracy estimate: "
                "92% in 5-fold cross-validation.")
            audio = gr.Audio(sources=["upload", "microphone"],
                             type="filepath", label="Audio clip")
            button = gr.Button("Recognize", variant="primary")
            result = gr.Label(num_top_classes=5,
                              label="Top 5 predictions")
            timing = gr.Markdown()
            button.click(recognize, inputs=audio,
                         outputs=[result, timing])
        with gr.Tab("Generate"):
            gr.Markdown(
                "Describe a sound. AudioLDM generates 5 s of audio, then "
                "two models judge it: CLAP (zero-shot) and our "
                "MobileNetV2. In our experiments this generator made "
                "plausible helicopter and engine sounds but failed on "
                "washing machine and airplane, and it did not improve "
                "the classifier. The first click loads the models and "
                "is slow.")
            prompt = gr.Textbox(label="Sound description",
                                value=PROMPTS["helicopter"][0])
            gr.Examples(examples=[[PROMPTS[c][0]] for c in PROMPTS],
                        inputs=prompt)
            steps = gr.Slider(10, 50, value=30, step=5,
                              label="Diffusion steps")
            seed = gr.Number(value=0, precision=0, label="Seed")
            gbtn = gr.Button("Generate", variant="primary")
            out_audio = gr.Audio(label="Generated clip", type="numpy",
                                 interactive=False)
            info = gr.Markdown()
            with gr.Row():
                out_clap = gr.Label(num_top_classes=5,
                                    label="CLAP zero-shot (top 5)")
                out_mnv2 = gr.Label(num_top_classes=5,
                                    label="Our MobileNetV2 (top 5)")
            gbtn.click(generate, inputs=[prompt, steps, seed],
                       outputs=[out_audio, out_clap, out_mnv2, info])

    demo.launch(server_name="127.0.0.1", share=False, inbrowser=True)


if __name__ == "__main__":
    main()