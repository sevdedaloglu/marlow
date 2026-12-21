"""A small instruct model that answers on this computer.

Library: Hugging Face Transformers.
Model: Qwen/Qwen2.5-1.5B-Instruct
About 1.5 billion parameters, loaded in 32-bit on CPU. No Ollama service and
no call to a hosted chat API. Generation is greedy so a second run matches.
"""

import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
LOCAL_DIR = Path("models/Qwen2.5-1.5B-Instruct")
PROMPTS = [
    "In two sentences, how should a music app greet someone who has not played anything yet?",
    "Name one risk of only recommending the most played songs, and one way to reduce it.",
]


def main():
    source = str(LOCAL_DIR) if (LOCAL_DIR / "model.safetensors").exists() else MODEL_ID
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.float32, low_cpu_mem_usage=True)
    model.eval()
    load_s = time.perf_counter() - started
    print(f"Loaded {MODEL_ID} in {load_s:.1f}s on CPU")
    log_lines = [f"model: {MODEL_ID}", f"load_s: {load_s:.1f}", ""]
    for prompt in PROMPTS:
        messages = [{"role": "user", "content": prompt}]
        chat = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(chat, return_tensors="pt")
        t0 = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=120,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        elapsed = time.perf_counter() - t0
        new_tokens = output.shape[-1] - inputs["input_ids"].shape[-1]
        text = tokenizer.decode(output[0, inputs["input_ids"].shape[-1] :], skip_special_tokens=True).strip()
        rate = new_tokens / elapsed if elapsed else 0
        print(f"\nQ: {prompt}")
        print(f"A: {text}")
        print(f"  {new_tokens} tokens in {elapsed:.1f}s  ({rate:.2f} tok/s)")
        log_lines.extend([f"Q: {prompt}", f"A: {text}", f"tokens: {new_tokens}  seconds: {elapsed:.1f}", ""])
    path = Path("outputs/local_llm.txt")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(log_lines), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
