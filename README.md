# Marlow

Sevde Daloglu, group 11-413a. Repository: https://github.com/sevdedaloglu/marlow

A local prototype for a small music service. Five ready-made models cover listener notes, spoken lines, a still photo, a short video, and a chat answer. A separate recommender ranks artists from Last.fm play counts. Nothing here calls a hosted model API, and none of the neural nets are trained in this repo.

## Layout

| Path | What it does | Library |
| --- | --- | --- |
| `apps/emotion_text.py` | Emotion of a short note | Hugging Face, DistilRoBERTa |
| `apps/speech_synth.py` | Text to a wav file | Hugging Face, MMS-TTS English |
| `apps/image_classify.py` | What is in a photo | Keras, MobileNetV2 |
| `apps/video_segments.py` | Pixel labels on a clip | PyTorch, DeepLabV3-ResNet50 |
| `apps/local_llm.py` | Short answers on CPU | Hugging Face, Qwen2.5 1.5B Instruct |
| `musicrec/` | Tags, play-count SVD, friend and chart shelves | scikit-learn |

The write-up for the course is `docs/REPORT.md`.

## Run

From this folder, with the packages in `requirements.txt`:

```text
py -3 -m unittest tests.test_recommender -v
py -3 -m musicrec.demo
py -3 apps/emotion_text.py
py -3 apps/speech_synth.py
py -3 apps/image_classify.py
py -3 apps/video_segments.py
py -3 apps/local_llm.py
```

The first run of each neural net downloads weights into the local Hugging Face or Torch cache. Qwen can also be loaded from `models/Qwen2.5-1.5B-Instruct` when that folder already contains `model.safetensors`. Outputs land in `outputs/`.

## Recommender data

`musicrec/data/` holds the HetRec 2011 Last.fm 2K tables published by GroupLens: play counts, tags, and friend links for 1,892 listeners. Play rows have no timestamps, so the offline split is random, not by time.
