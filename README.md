# Run Qwen4-35B-A3B (Uncensored) on Free Kaggle GPUs

A complete, step-by-step guide to running **Qwen4-35B-A3B-Unbound Q4_K_M** (an uncensored/abliterated 35B Mixture-of-Experts model, ~3B active parameters per token) on Kaggle's free **2x NVIDIA Tesla T4** GPUs with llama.cpp, including **MTP (multi-token prediction) speculative decoding**, and exposing it as an **OpenAI-compatible API** you can use from your own laptop (DeepSeek Harness, Pi, or any OpenAI-compatible client).

Verified working on 13 December 2026:

| Configuration | Generation speed |
|---|---|
| No MTP | 26.12 tok/s |
| MTP draft n-max 2 | 26.75 tok/s |
| **MTP draft n-max 3** | **26.98 tok/s** |

That is genuinely good for a 35B model on free hardware.

---

## How it works

- Kaggle gives you **2x Tesla T4 (16GB each)**, about **30 GPU hours/week**, sessions up to 12 hours. Phone verification is required for GPU access.
- The model is **split into two shards**:
  - Main shard (~22GB): the transformer/MoE weights. Split across both T4s.
  - Engram/PLE shard (~14GB): a large n-gram embedding table. Kept on **CPU/RAM** via mmap, so it does not eat VRAM.
- Total download is **37.3GB**, which is why everything lives in `/kaggle/temp` (scratch space). `/kaggle/working` is capped at ~20GB and is only used for the small compiled binary you save between sessions.
- `llama-server` serves an OpenAI-compatible API on `127.0.0.1:8080` inside the notebook. A Cloudflare quick tunnel + API key exposes it to your laptop.

> A Google AI/Colab subscription does **not** upgrade Kaggle. Kaggle is a separate, free service.

---

## Prerequisites

1. A Kaggle account with **phone verification** done (required for GPU + internet).
2. Nothing else. No local GPU, no paid plan.

---

## Step 0: Create the notebook and set options

1. Kaggle → **Create → New Notebook**.
2. Right panel → **Session options**:
   - **Accelerator: GPU T4 x2**
   - **Internet: On**
   - Persistence: leave as **No persistence**
   - Environment: leave as **Pin to original environment**

## Step 1: Verify the GPUs

Replace the default template cell with this and run it (Shift + Enter):

```python
!mkdir -p /kaggle/temp
!nvidia-smi
!free -h
!df -h /kaggle/temp /kaggle/working
```

Expected: two Tesla T4s with 15360MiB each, ~31GiB system RAM, `/kaggle/working` ~20G.

> `/kaggle/temp` may not exist by default. Always `mkdir -p` it first.

## Step 2: Build llama.cpp from source (~40 minutes, one time)

Qwen4 needs a recent llama.cpp (build b12969 or newer; older builds fail with `unknown architecture qwen4exp`). Kaggle's preinstalled packages are too old, so build it yourself.

**Critical flag:** `-DGGML_CUDA_NO_VMM=ON`. Without it, CMake fails on Kaggle with:

```
Target "ggml-cuda" links to: CUDA::cuda_driver but the target was not found.
```

Run this cell:

```python
%%bash
cd /kaggle/temp
git clone https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build \
  -DGGML_CUDA=ON \
  -DGGML_CUDA_NO_VMM=ON \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --config Release -j4 --target llama-server llama-cli
/kaggle/temp/llama.cpp/build/bin/llama-server --version
/kaggle/temp/llama.cpp/build/bin/llama-cli --list-devices
```

Notes:

- `75` is the T4's compute capability (Turing).
- Kaggle has only 4 CPU cores, so this takes roughly **40 minutes**. The `%%bash` cell buffers output, so you will **not** see live progress percentages. The red/full CPU bar is your progress indicator.
- To check progress from a second cell while it compiles:
  ```bash
  find /kaggle/temp/llama.cpp/build -name '*.o' | wc -l
  ```
- Success looks like:
  ```
  version: 1.1.1-dev (build 1, commit ...)
  Available devices:
    CUDA0: Tesla T4 (14911 MiB, 14806 MiB free)
    CUDA1: Tesla T4 (14911 MiB, 14806 MiB free)
  ```

## Step 3: Download the model (~5-6 minutes)

```python
!pip install -q -U huggingface-hub
!hf download nokeepai/Qwen4-35B-A3B-Unbound-GGUF Q4_K_M/Qwen4-35B-A3B-Unbound-Q4_K_M-00001-of-00002.gguf Q4_K_M/Qwen4-35B-A3B-Unbound-Q4_K_M-00002-of-00002.gguf --local-dir /kaggle/temp/models/qwen4
!ls -lh /kaggle/temp/models/qwen4/Q4_K_M/
```

Expected: 37.3GB total, main shard ~22G, engram shard ~14G. Both shards must stay in the same folder. You pass shard 1 to llama-server; shard 2 is auto-loaded as the engram table.

> pip may print dependency-conflict warnings after upgrading `huggingface-hub`. They are harmless for this task.

## Step 4: Start the server (with MTP) and chat

> This step assumes Step 2 (build) and Step 3 (download) ran in the **same session**. `/kaggle/temp` is wiped when a session stops, so in a new session this cell fails with `FileNotFoundError: /kaggle/temp/llama.cpp/build/bin/llama-server`. In that case do not rerun Steps 2-4; use the one-cell bootstrap under "Restarting later" instead, which unpacks your saved binary to `/kaggle/temp/llama-bin/llama-server`.

This is the exact configuration that was verified. Run it as one cell:

```python
import subprocess, time, requests

MODEL = "/kaggle/temp/models/qwen4/Q4_K_M/Qwen4-35B-A3B-Unbound-Q4_K_M-00001-of-00002.gguf"
SERVER = "/kaggle/temp/llama.cpp/build/bin/llama-server"
LOG = open("/kaggle/temp/llama-server.log", "w")

cmd = [
    SERVER, "-m", MODEL,
    "-ngl", "99",                        # all layers on GPU
    "--split-mode", "layer",             # split layers across GPUs
    "--tensor-split", "1,1",             # equal split on both T4s
    "-c", "131072",                      # 128K context (default)
    "-np", "1",                          # one parallel slot
    "-b", "4096", "-ub", "1024",         # prefill batch sizes
    "-t", "4",                           # CPU threads
    "-fa", "on",                         # flash attention
    "--jinja",                           # chat template + tool calling
    "--cache-type-k", "q8_0",            # quantized KV cache
    "--cache-type-v", "q8_0",
    "--cache-prompt",                    # reuse system-prompt prefill
    "--load-mode", "mmap",
    "--lazy-mode", "on",
    "-ot", "per_layer_token_embd=CPU",   # engram table stays on CPU
    "--spec-type", "draft-mtp",          # MTP speculative decoding
    "--spec-draft-n-max", "3",           # best measured value
    "--temp", "0.7", "--top-p", "0.95", "--top-k", "20",
    "--alias", "qwen4-unbound",
    "--host", "127.0.0.1", "--port", "8080",
]
proc = subprocess.Popen(cmd, stdout=LOG, stderr=subprocess.STDOUT)
print("Server PID:", proc.pid, "- loading...")

for i in range(120):
    if proc.poll() is not None:
        print(open("/kaggle/temp/llama-server.log").read()[-4000:])
        raise RuntimeError("Server exited, see log above")
    try:
        if requests.get("http://127.0.0.1:8080/health", timeout=2).status_code == 200:
            print("Server ready")
            break
    except requests.RequestException:
        pass
    time.sleep(5)

history = [{"role": "system", "content": "You are a helpful assistant."}]

def chat(prompt, max_tokens=2048):
    history.append({"role": "user", "content": prompt})
    r = requests.post("http://127.0.0.1:8080/v1/chat/completions", json={
        "model": "qwen4-unbound",
        "messages": history,
        "max_tokens": max_tokens,
        "temperature": 0.7, "top_p": 0.95, "top_k": 20,
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }, timeout=1800)
    data = r.json()
    reply = data["choices"][0]["message"]["content"]
    history.append({"role": "assistant", "content": reply})
    print(reply)
    print("\n--- timings:", data.get("timings"))
    return reply

chat("Explain mixture-of-experts models in a few paragraphs.")
```

Reset the conversation any time with `history.clear()` and re-adding the system message.

### About MTP

MTP (multi-token prediction) uses the model's built-in draft head to predict several tokens at once, then verifies them in one pass. Measured on 2x T4 with this exact setup:

| Setting | Prompt speed | Generation | Draft acceptance |
|---|---|---|---|
| No MTP | 41 tok/s | 26.12 tok/s | - |
| `--spec-draft-n-max 2` | 68 tok/s | 26.75 tok/s | 51% (219/428) |
| `--spec-draft-n-max 3` | 84 tok/s | **26.98 tok/s** | 42% (244/582) |

Keep **n-max 3**. n-max 4 flattens or reverses. The gain is modest because the two-GPU layer split and CPU engram lookups are the real bottlenecks, but output quality is identical either way, so there is no downside.

## Step 5: Save the compiled binary (do this before stopping!)

The compile is the only slow step. Save the binary so you never repeat it:

```python
!tar -czf /kaggle/working/llama-bin.tgz -C /kaggle/temp/llama.cpp/build bin
!ls -lh /kaggle/working/llama-bin.tgz
```

Expect ~66MB. Then click **Save Version** (top right) → **Quick Save**.

> Do **not** choose "Save & Run All". That reruns every cell, including the 40-minute compile and the model download.

The 37.3GB model cannot be saved (`/kaggle/working` caps at ~20GB), so it redownloads each session (~5.5 minutes). That is the trade-off for a free 35B model.

## Step 6: Expose it as an API for your laptop

Restart the server with an API key, then open a Cloudflare quick tunnel. The included [`bootstrap.py`](bootstrap.py) does this plus everything else in one cell (see "Restarting later" below). The essentials:

```bash
# server gets:  --api-key <random-key>
# tunnel:
wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /kaggle/temp/cloudflared
chmod +x /kaggle/temp/cloudflared
/kaggle/temp/cloudflared tunnel --url http://127.0.0.1:8080
```

The tunnel prints a URL like `https://some-random-words.trycloudflare.com`. Your OpenAI-compatible base URL is that plus `/v1`.

**Security:** never expose the server without `--api-key`, and never share the URL + key. Together they are full access to your Kaggle quota and an uncensored model. The quick-tunnel URL and the generated key change every session.

> The tunnel hostname can take 30-90 seconds to resolve in DNS after creation. If your first check fails with "Name or service not known", wait and retry. The server is fine.

### Connect DeepSeek Harness (or any OpenAI-compatible client)

DeepSeek Harness → **Settings → Models → Add a custom provider**:

| Field | Value |
|---|---|
| Provider ID | `kaggle-qwen` |
| Base URL | `https://<your-tunnel>.trycloudflare.com/v1` |
| Protocol | `openai-completions` |
| API key | the key printed by the bootstrap cell |
| Model ID | `qwen4-unbound` |

Click **Fetch available models** if offered, select `qwen4-unbound`, save, and prompt. Inference runs on the Kaggle T4s; the client UI costs the GPU nothing.

If the client errors on roles or token fields, add this compat block to the provider in `$DSH_HOME/settings.yaml`:

```yaml
compat:
  supportsDeveloperRole: false
  maxTokensField: max_tokens
```

A dependency-free terminal chat client is included as [`kaggle-qwen-chat.py`](kaggle-qwen-chat.py):

```bash
export QWEN_BASE_URL="https://<your-tunnel>.trycloudflare.com/v1"
export QWEN_API_KEY="your-key"
python3 kaggle-qwen-chat.py
```

> The first prompt from an agent harness can take ~1 minute: the harness sends a huge system prompt + tool definitions (15-30K tokens) that must be prefilled, plus thinking tokens, plus cold engram paging. Later turns reuse the prompt cache and are much faster. Set thinking/reasoning to low for snappier replies.

## Restarting later (one cell)

Every new session:

1. Open the notebook. Confirm **GPU T4 x2** and **Internet On**.
2. Optional: attach a `llama-bin.tgz` Kaggle dataset as Input if you have one. Not required anymore.
3. Run the single bootstrap cell from [`bootstrap.py`](bootstrap.py) (or import [`Qwen4-Kaggle-OneCell-Bootstrap.ipynb`](Qwen4-Kaggle-OneCell-Bootstrap.ipynb)). Binary lookup order: attached `llama-bin.tgz` first, then the prebuilt tarball from this repo's GitHub release `llama-bin-v1` (built for Kaggle T4, no 40-minute build), and only if that download fails does it build llama.cpp from source (~40 minutes) as a last resort. It then downloads the model if missing, starts the server with MTP + API key, starts the keepalive proxy and tunnel, verifies externally, and prints the client config.
4. Paste the new Base URL + API key into your client.

Total: ~7-10 minutes, mostly the model download.

Optional: add a Kaggle secret named `QWEN_API_KEY` (Add-ons → Secrets) and the bootstrap will use that fixed key every session, so only the Base URL changes. A fixed hostname is also possible with a Cloudflare named tunnel on your own domain.

## Shutting down

1. **Save Version → Quick Save** (preserves cells + binary).
2. **Stop session** (session/power menu). Confirm the status reads "Draft Session off".
3. Only then close the browser tab.

Closing the tab without stopping the session leaves the GPU running and burning your weekly quota.

## Context size: 64K, 128K, or 256K?

Only 10 of the 40 layers keep a KV cache, so context is cheap: at q8_0 the KV cache is ~1.34GB total at 128K and ~2.68GB at 256K, split across both GPUs. Both fit. The bootstrap defaults to 128K (`-c 131072`) since 17 Dec 2026, after a long DeepSeek Harness session hit 67,663 tokens and died against the old 64K limit. Change to `-c 262144` for 256K.

The catch is time, not memory: prefilling 128K-256K tokens takes minutes, generation slows at very long filled context, and your client must declare the same context window or it will compact early. **128K is the sweet spot** for agent work.

## Troubleshooting

| Problem | Cause / fix |
|---|---|
| CMake: `CUDA::cuda_driver target was not found` | Missing `-DGGML_CUDA_NO_VMM=ON` in the build flags. |
| `df: /kaggle/temp: No such file or directory` | Run `mkdir -p /kaggle/temp` first. |
| `unknown architecture qwen4exp` | llama.cpp too old. Rebuild from current master (b12969+). |
| Compile cell shows no progress | Normal. `%%bash` buffers output. Watch the CPU bar or count `.o` files. |
| Model download fills disk | Model must go to `/kaggle/temp`, never `/kaggle/working` (20GB cap). |
| Tunnel check: "Name or service not known" | DNS propagation. Wait 30-90s and retry the check; do not rerun everything. |
| First harness prompt takes ~1 minute | System-prompt prefill + thinking + cold engram. Later turns are cached. Lower thinking level. |
| "Failed to save draft" / ConcurrencyViolation | Kaggle draft conflict, and the save may NOT have captured `llama-bin.tgz` (seen 16 Dec 2026: Output was 76KiB, not ~66MB, binary lost). After every Save Version > Quick Save, verify Output shows ~66MB before stopping. If it shows KiB, save again. |
| `FileNotFoundError: /kaggle/temp/llama.cpp/build/bin/llama-server` in Step 4 | The build from Step 2 is not in this session (skipped, failed, or session restarted and `/kaggle/temp` was wiped). First time: run Step 2. Returning user: attach saved output as Input and run the bootstrap cell instead of Steps 2-4. |
| `llama-bin.tgz` missing, or `ReadError: empty file` unpacking it | No problem anymore: rerun the bootstrap cell and it downloads the prebuilt binary from this repo's GitHub release `llama-bin-v1`. It only builds from source (~40 minutes) if that download also fails. Note Kaggle Quick Save does not persist `/kaggle/working` files, and attaching this notebook as Input does not mount its output files; to keep your own build, download `llama-bin.tgz` and upload it as a Kaggle dataset. |
| Tunnel: `quick tunnel provisioning failed with status 429` | Cloudflare rate-limited quick-tunnel creation from Kaggle's shared egress IP. Server is fine. The bootstrap cell retries the tunnel 5 times, 45 seconds apart, without touching the server. If all 5 fail, wait 10 minutes and rerun the cell, or use a named tunnel on your own domain. |
| CMake: `CUDA Toolkit not found` / `Could not find nvcc` | The session has no GPU attached. Set Accelerator to **GPU T4 x2** (right panel, Session options), accept the session restart, then rerun the build/bootstrap cell. Verify with `!nvidia-smi` showing two T4s. |
| Client: `other side closed (UND_ERR_SOCKET)`, server log `cancel task`, or tunnel `502 No tunnel here` | Agent clients send ~15k-token prompts; prefill is ~75s of silence and llama-server sends no bytes until the first token, so free tunnels kill the connection. The bootstrap now puts a keepalive proxy on port 8081 in front of the server (SSE `: keepalive` every 10s during prefill) and points both tunnels at it. If you are mid-session on an old bootstrap, run a tunnel-only rescue cell that starts the proxy and a fresh tunnel to 8081; do not rebuild. |
| Quota draining while idle | You closed the tab without stopping the session. Always Stop session. |

## Files in this repo

- [`bootstrap.py`](bootstrap.py) - the one-cell restart script (paste into a Kaggle code cell).
- [`Qwen4-Kaggle-OneCell-Bootstrap.ipynb`](Qwen4-Kaggle-OneCell-Bootstrap.ipynb) - the same as an importable notebook.
- [`kaggle-qwen-chat.py`](kaggle-qwen-chat.py) - tiny terminal chat client for your laptop, zero dependencies.

## Notes and limits

- Kaggle quota: ~30 GPU hours/week, 12-hour max sessions. Stop sessions when idle.
- Keep the endpoint private and authenticated. Do not deploy an uncensored model publicly without a moderation layer.
- Respect Kaggle's terms of use; this is for personal experimentation.
- Model: [nokeepai/Qwen4-35B-A3B-Unbound-GGUF](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF). A stock (censored) alternative with the same split-shard layout is Unsloth's Qwen4-35B-A3B GGUF.
