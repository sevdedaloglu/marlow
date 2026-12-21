"""Text: which emotion a short listener note carries.

Library: Hugging Face Transformers.
Model: j-hartmann/emotion-english-distilroberta-base
A distilled RoBERTa fine-tuned on six emotions. It is not a positive/negative
sentiment head. The weights are downloaded once and then read from the local
Hugging Face cache. Nothing is sent to a hosted inference API.
"""

import json
import time
from pathlib import Path

from transformers import pipeline

MODEL_ID = "j-hartmann/emotion-english-distilroberta-base"
NOTES = [
    "The encore hit and I just stood there, grinning at an empty stage.",
    "They cut our band from the festival and did not even write back.",
    "Walking home with the headphones on, the street felt quieter than it was.",
    "That bass line still lands in my stomach before the chorus does.",
    "I have no idea what this song is about, and I like that.",
]


def main():
    started = time.perf_counter()
    classifier = pipeline("text-classification", model=MODEL_ID, top_k=None, device=-1)
    load_s = time.perf_counter() - started
    rows = []
    print(f"Loaded {MODEL_ID} in {load_s:.1f}s")
    for note in NOTES:
        t0 = time.perf_counter()
        scores = classifier(note)[0]
        elapsed = time.perf_counter() - t0
        scores = sorted(scores, key=lambda item: item["score"], reverse=True)
        top = scores[0]
        print(f"\n{note}")
        print(f"  {top['label']}  {top['score']:.2%}  ({elapsed * 1000:.0f} ms)")
        rows.append(
            {
                "text": note,
                "label": top["label"],
                "score": round(float(top["score"]), 4),
                "latency_ms": round(elapsed * 1000, 1),
                "distribution": [
                    {"label": item["label"], "score": round(float(item["score"]), 4)} for item in scores
                ],
            }
        )
    out = Path("outputs/emotion_text.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": MODEL_ID, "load_s": round(load_s, 2), "notes": rows}, indent=2), encoding="utf-8")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
