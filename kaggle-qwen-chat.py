#!/usr/bin/env python3
"""Light terminal chat client for the Kaggle Qwen4 llama-server tunnel.

Usage:
  export QWEN_BASE_URL="https://xxxx.trycloudflare.com/v1"
  export QWEN_API_KEY="your-key"
  python3 kaggle-qwen-chat.py

Commands inside chat: /clear resets history, /exit quits.
No dependencies beyond the Python standard library.
"""
import json
import os
import sys
import urllib.request

BASE = os.environ.get("QWEN_BASE_URL", "").rstrip("/")
KEY = os.environ.get("QWEN_API_KEY", "")
MODEL = os.environ.get("QWEN_MODEL", "qwen4-unbound")

if not BASE or not KEY:
    sys.exit("Set QWEN_BASE_URL and QWEN_API_KEY first (see header of this file).")

history = [{"role": "system", "content": "You are a helpful assistant."}]
print(f"Connected target: {BASE}  model: {MODEL}")
print("Type /clear to reset, /exit to quit.\n")

while True:
    try:
        prompt = input("you> ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        break
    if not prompt:
        continue
    if prompt == "/exit":
        break
    if prompt == "/clear":
        history = history[:1]
        print("history cleared\n")
        continue

    history.append({"role": "user", "content": prompt})
    body = json.dumps({
        "model": MODEL,
        "messages": history,
        "stream": True,
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 20,
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }).encode()
    req = urllib.request.Request(
        f"{BASE}/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
    )
    answer = ""
    print("qwen> ", end="", flush=True)
    try:
        with urllib.request.urlopen(req, timeout=1800) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                text = delta.get("content") or ""
                if text:
                    answer += text
                    print(text, end="", flush=True)
    except Exception as e:
        print(f"\n[error: {e}]")
        history.pop()
        continue
    print("\n")
    history.append({"role": "assistant", "content": answer})
