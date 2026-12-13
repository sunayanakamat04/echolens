"""EchoLens local demo.  Run: python -m src.demo_app"""
import json
from pathlib import Path

import gradio as gr
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torchaudio.functional import resample

from src.models.mobilenetv2 import build

ROOT = Path(__file__).resolve().parents[1]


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
    labels = [n.replace("_", " ") for n in meta["classes"]]
    weights = ROOT / meta["weights_file"]
    if not weights.is_file():
        raise SystemExit("Missing demo checkpoint: %s" % weights)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build(n_classes=len(labels), pretrained=False)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    print("Loaded %s on %s: %d classes." % (weights.name, device, len(labels)))

    def recognize(path):
        wave = load_clip(path, meta["sample_rate"], meta["clip_seconds"])
        batch = wave.unsqueeze(0).to(device)
        use_amp = device == "cuda"
        with torch.inference_mode():
            with torch.autocast(device, dtype=torch.float16, enabled=use_amp):
                logits = model(batch)
            probs = logits[0].float().softmax(dim=0).cpu().tolist()
        return dict(zip(labels, probs))

    with gr.Blocks(title="EchoLens") as demo:
        gr.Markdown("# EchoLens")
        with gr.Tab("Recognize"):
            gr.Markdown(
                "Upload a WAV/MP3 or record a sound. The model uses the "
                "first 5 seconds and pads shorter clips with silence."
            )
            audio = gr.Audio(
                sources=["upload", "microphone"],
                type="filepath",
                label="Audio clip",
            )
            button = gr.Button("Recognize", variant="primary")
            result = gr.Label(num_top_classes=5, label="Top 5 predictions")
            button.click(recognize, inputs=audio, outputs=result)

    demo.launch(server_name="127.0.0.1", share=False, inbrowser=True)


if __name__ == "__main__":
    main()