"""Audio: speak a short line. This is synthesis, not transcription.

Library: Hugging Face Transformers.
Model: facebook/mms-tts-eng
A small VITS network from Meta's Massively Multilingual Speech project.
Text goes in, a waveform comes out, and the file stays on this machine.
"""

import time
import wave
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, VitsModel

MODEL_ID = "facebook/mms-tts-eng"
LINES = [
    "Your evening queue is ready. Three artists you have not played this month.",
    "Low battery. The rest of this record can wait until the train.",
]


def _write_wav(path: Path, samples: np.ndarray, rate: int):
    pcm = np.clip(samples, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm.tobytes())


def main():
    out_dir = Path("outputs/voice")
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = VitsModel.from_pretrained(MODEL_ID)
    model.eval()
    load_s = time.perf_counter() - started
    rate = int(model.config.sampling_rate)
    print(f"Loaded {MODEL_ID} in {load_s:.1f}s  sample_rate={rate}")
    for index, line in enumerate(LINES, start=1):
        t0 = time.perf_counter()
        inputs = tokenizer(line, return_tensors="pt")
        with torch.inference_mode():
            waveform = model(**inputs).waveform
        samples = waveform.squeeze().cpu().numpy()
        elapsed = time.perf_counter() - t0
        path = out_dir / f"line_{index}.wav"
        _write_wav(path, samples, rate)
        seconds = len(samples) / rate
        print(f"\n{line}")
        print(f"  {path}  audio={seconds:.2f}s  synth={elapsed:.2f}s  rtf={elapsed / seconds:.2f}")


if __name__ == "__main__":
    main()
