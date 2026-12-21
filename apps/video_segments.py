"""Video: label every pixel in sampled frames, instead of drawing boxes.

Library: torchvision (PyTorch).
Model: DeepLabV3 with a ResNet-50 backbone, trained on PASCAL VOC.
OpenCV only reads the file and writes the color overlay. The network is PyTorch.
Frames are sampled across the clip so a CPU can finish the pass.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50

VIDEO = Path("samples/street.avi")
FRAME_BUDGET = 24
PALETTE = np.array(
    [
        [0, 0, 0],
        [128, 0, 0],
        [0, 128, 0],
        [128, 128, 0],
        [0, 0, 128],
        [128, 0, 128],
        [0, 128, 128],
        [128, 128, 128],
        [64, 0, 0],
        [192, 0, 0],
        [64, 128, 0],
        [192, 128, 0],
        [64, 0, 128],
        [192, 0, 128],
        [64, 128, 128],
        [192, 128, 128],
        [0, 64, 0],
        [128, 64, 0],
        [0, 192, 0],
        [128, 192, 0],
        [0, 64, 128],
    ],
    dtype=np.uint8,
)


def main():
    if not VIDEO.exists():
        raise FileNotFoundError(VIDEO)
    weights = DeepLabV3_ResNet50_Weights.DEFAULT
    started = time.perf_counter()
    model = deeplabv3_resnet50(weights=weights)
    model.eval()
    load_s = time.perf_counter() - started
    preprocess = weights.transforms()
    categories = list(weights.meta["categories"])

    capture = cv2.VideoCapture(str(VIDEO))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open {VIDEO}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS) or 10
    indexes = np.linspace(0, max(frame_count - 1, 0), num=min(FRAME_BUDGET, frame_count), dtype=int)

    out_dir = Path("outputs/scenes")
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_dir / "overlay.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (width, height),
    )
    totals = np.zeros(len(categories), dtype=np.int64)
    infer_s = 0.0
    saved_still = False
    for frame_index in indexes:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, frame = capture.read()
        if not ok:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        batch = preprocess(Image.fromarray(rgb)).unsqueeze(0)
        t0 = time.perf_counter()
        with torch.inference_mode():
            logits = model(batch)["out"]
        infer_s += time.perf_counter() - t0
        labels = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
        labels = cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST)
        counts = np.bincount(labels.ravel(), minlength=len(categories))
        totals[: len(counts)] += counts
        color = PALETTE[labels % len(PALETTE)]
        blended = cv2.addWeighted(frame, 0.55, cv2.cvtColor(color, cv2.COLOR_RGB2BGR), 0.45, 0)
        writer.write(blended)
        if not saved_still:
            cv2.imwrite(str(out_dir / "overlay_frame.jpg"), blended)
            saved_still = True
    capture.release()
    writer.release()

    pixels = int(totals.sum()) or 1
    print(f"Loaded DeepLabV3-ResNet50 in {load_s:.1f}s")
    print(f"Video {VIDEO.name}  {width}x{height}  {frame_count} frames  sampled {len(indexes)}")
    print(f"Inference {infer_s:.1f}s  ({infer_s / max(len(indexes), 1):.2f}s per sampled frame)")
    print("Share of labeled pixels, background omitted:")
    order = np.argsort(totals)[::-1]
    for class_index in order:
        label = categories[class_index].replace("_", "")
        if "background" in label or totals[class_index] == 0:
            continue
        share = totals[class_index] / pixels
        if share < 0.005:
            continue
        print(f"  {categories[class_index]:<16} {share:.1%}")
    print(f"Wrote {out_dir / 'overlay.mp4'}")


if __name__ == "__main__":
    main()
