"""Build the figures embedded in the Word report from saved run outputs."""

import json
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
FONT = ImageFont.truetype(r"C:\Windows\Fonts\consola.ttf", 18)
FONT_SM = ImageFont.truetype(r"C:\Windows\Fonts\consola.ttf", 16)


def read_text(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16")
    return raw.decode("utf-8", errors="replace")


def console(name: str, lines: list[str], width_chars: int = 92):
    wrapped = []
    for line in lines:
        text = line.replace("\t", "    ")
        if not text:
            wrapped.append("")
            continue
        while len(text) > width_chars:
            wrapped.append(text[:width_chars])
            text = text[width_chars:]
        wrapped.append(text)
    pad = 18
    line_h = 24
    width = width_chars * 11 + pad * 2
    height = pad * 2 + 28 + line_h * len(wrapped)
    image = Image.new("RGB", (width, height), "#1e1e1e")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, width, 32), fill="#2d2d2d")
    draw.text((pad, 6), name, font=FONT_SM, fill="#9cdcfe")
    y = 44
    for line in wrapped:
        draw.text((pad, y), line, font=FONT, fill="#d4d4d4")
        y += line_h
    image.save(FIG / f"{name}.png")


def waveform():
    path = ROOT / "outputs" / "voice" / "line_1.wav"
    with wave.open(str(path)) as handle:
        frames = handle.readframes(handle.getnframes())
        rate = handle.getframerate()
        count = handle.getnframes()
    import array

    samples = array.array("h")
    samples.frombytes(frames)
    width, height = 980, 280
    image = Image.new("RGB", (width, height), "#111418")
    draw = ImageDraw.Draw(image)
    draw.text((16, 12), "line_1.wav   16 kHz   spoken prompt", font=FONT_SM, fill="#9cdcfe")
    bins = 900
    step = max(1, len(samples) // bins)
    mid = 160
    for i in range(bins):
        chunk = samples[i * step : (i + 1) * step]
        if not chunk:
            break
        peak = max(abs(v) for v in chunk) / 32768
        bar = int(peak * 100)
        x = 40 + i
        draw.line((x, mid - bar, x, mid + bar), fill="#4fc3f7")
    seconds = count / rate
    draw.text((16, 248), f"{seconds:.2f} s of audio written by apps/speech_synth.py", font=FONT_SM, fill="#bbbbbb")
    image.save(FIG / "waveform.png")


def main():
    emotion = json.loads((ROOT / "outputs" / "emotion_text.json").read_text(encoding="utf-8"))
    emotion_lines = [emotion["model"], f"load {emotion['load_s']:.1f}s", ""]
    for note in emotion["notes"]:
        emotion_lines.append(note["text"])
        emotion_lines.append(f"  {note['label']}  {note['score']:.1%}  {note['latency_ms']:.0f} ms")
        emotion_lines.append("")
    console("emotion", emotion_lines)

    image_lines = []
    for raw in read_text(ROOT / "outputs" / "image_run.txt").splitlines():
        text = raw.strip()
        if text.startswith(("Loaded MobileNet", "Image samples", "Forward pass", "1.", "2.", "3.", "4.", "5.")):
            image_lines.append(text)
    console("image", image_lines, width_chars=64)

    llm_lines = read_text(ROOT / "outputs" / "local_llm.txt").splitlines()
    console("llm", llm_lines, width_chars=88)

    recsys = read_text(ROOT / "outputs" / "recsys_demo.txt").splitlines()
    console("recsys", recsys, width_chars=104)

    tests = []
    for raw in read_text(ROOT / "outputs" / "unittest_clean.txt").splitlines():
        text = raw.strip()
        if not text or text.startswith("+") or "CategoryInfo" in text or "RemoteException" in text or text.startswith("py :"):
            continue
        tests.append(text)
    console("tests", tests, width_chars=150)

    waveform()
    print("figures", len(list(FIG.glob('*'))))


if __name__ == "__main__":
    main()
