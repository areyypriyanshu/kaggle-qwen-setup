# ============================================================
# QWEN4 KAGGLE BOOTSTRAP - ONE CELL DOES EVERYTHING
# 1) unpacks saved llama.cpp binary (no recompile)
# 2) downloads model if missing (~5.5 min first time per session)
# 3) starts llama-server (64K ctx, MTP n-max 3, API key)
# 4) starts Cloudflare tunnel
# 5) prints DeepSeek Harness config
# Before first run: attach your saved notebook output as Input
# (right panel > Input > Add Input > Your Work > this notebook)
# so llama-bin.tgz is found automatically.
# ============================================================
import subprocess, time, requests, secrets, re, os, glob, tarfile, signal

os.makedirs("/kaggle/temp", exist_ok=True)

# ---------- 1. binary ----------
BIN_DIR = "/kaggle/temp/llama-bin"
SERVER = f"{BIN_DIR}/llama-server"
if not os.path.exists(SERVER):
    candidates = glob.glob("/kaggle/input/**/llama-bin.tgz", recursive=True) + \
                 (["/kaggle/working/llama-bin.tgz"] if os.path.exists("/kaggle/working/llama-bin.tgz") else [])
    if not candidates:
        raise RuntimeError("llama-bin.tgz not found. Attach your saved notebook output as Input first (right panel > Input > Add Input > Your Work), then rerun this cell.")
    if os.path.getsize(candidates[0]) < 1_000_000:
        raise RuntimeError(f"{candidates[0]} is empty/corrupt ({os.path.getsize(candidates[0])} bytes, expected ~66MB). The binary was not saved correctly. Rerun Step 2 (build), then Step 5 and verify the tarball is ~66MB before Save Version.")
    print("Unpacking binary from", candidates[0])
    os.makedirs(BIN_DIR, exist_ok=True)
    with tarfile.open(candidates[0]) as tf:
        tf.extractall("/kaggle/temp/_bin_extract")
    # tgz contains bin/ folder
    subprocess.run(f"cp -r /kaggle/temp/_bin_extract/bin/* {BIN_DIR}/ && chmod +x {BIN_DIR}/*", shell=True, check=True)
print("Binary ready:", SERVER)

# ---------- 2. model ----------
MODEL = "/kaggle/temp/models/qwen4/Q4_K_M/Qwen4-35B-A3B-Unbound-Q4_K_M-00001-of-00002.gguf"
ENGRAM = "/kaggle/temp/models/qwen4/Q4_K_M/Qwen4-35B-A3B-Unbound-Q4_K_M-00002-of-00002.gguf"
if not (os.path.exists(MODEL) and os.path.exists(ENGRAM)):
    print("Downloading model 37.3GB, about 5-6 minutes...")
    subprocess.run(["pip", "install", "-q", "-U", "huggingface-hub"], check=False)
    subprocess.run(["hf", "download", "nokeepai/Qwen4-35B-A3B-Unbound-GGUF",
                    "Q4_K_M/Qwen4-35B-A3B-Unbound-Q4_K_M-00001-of-00002.gguf",
                    "Q4_K_M/Qwen4-35B-A3B-Unbound-Q4_K_M-00002-of-00002.gguf",
                    "--local-dir", "/kaggle/temp/models/qwen4"], check=True)
print("Model ready")

# ---------- 3. server ----------
subprocess.run(["pkill", "-f", "llama-server"], check=False)
subprocess.run(["pkill", "-f", "cloudflared"], check=False)
time.sleep(3)

try:
    from kaggle_secrets import UserSecretsClient
    API_KEY = UserSecretsClient().get_secret("QWEN_API_KEY")
    print("Using fixed API key from Kaggle secrets")
except Exception:
    API_KEY = secrets.token_urlsafe(24)
    print("No QWEN_API_KEY secret found, generated a new key")
LOG = open("/kaggle/temp/llama-server-api.log", "w")
cmd = [SERVER, "-m", MODEL,
       "-ngl", "99", "--split-mode", "layer", "--tensor-split", "1,1",
       "-c", "65536", "-np", "1", "-b", "4096", "-ub", "1024", "-t", "4",
       "-fa", "on", "--jinja",
       "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--cache-prompt",
       "--load-mode", "mmap", "--lazy-mode", "on",
       "-ot", "per_layer_token_embd=CPU",
       "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
       "--temp", "0.7", "--top-p", "0.95", "--top-k", "20",
       "--alias", "qwen4-unbound", "--api-key", API_KEY,
       "--host", "127.0.0.1", "--port", "8080"]
proc = subprocess.Popen(cmd, stdout=LOG, stderr=subprocess.STDOUT)
print("Server PID:", proc.pid, "- loading...")
headers = {"Authorization": f"Bearer {API_KEY}"}
for i in range(120):
    if proc.poll() is not None:
        print(open("/kaggle/temp/llama-server-api.log").read()[-4000:])
        raise RuntimeError("Server exited, see log above")
    try:
        if requests.get("http://127.0.0.1:8080/health", headers=headers, timeout=2).status_code == 200:
            print("Server ready")
            break
    except requests.RequestException:
        pass
    time.sleep(5)

# ---------- 4. tunnel ----------
if not os.path.exists("/kaggle/temp/cloudflared"):
    subprocess.run(["wget", "-q",
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
        "-O", "/kaggle/temp/cloudflared"], check=True)
    subprocess.run(["chmod", "+x", "/kaggle/temp/cloudflared"], check=True)
TLOG = open("/kaggle/temp/cloudflared.log", "w")
tunnel_proc = subprocess.Popen(["/kaggle/temp/cloudflared", "tunnel", "--url", "http://127.0.0.1:8080"],
                               stdout=TLOG, stderr=subprocess.STDOUT)
url = None
for i in range(60):
    time.sleep(2)
    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open("/kaggle/temp/cloudflared.log").read())
    if m:
        url = m.group(0); break
if not url:
    print(open("/kaggle/temp/cloudflared.log").read()[-3000:])
    raise RuntimeError("Tunnel URL not found, see log above")

# ---------- 5. verify + print ----------
# Tunnel DNS can take 30-90s to resolve. Retry, never crash here:
# server + tunnel are already running even if this check is slow.
status = None
for attempt in range(24):
    try:
        status = requests.get(f"{url}/v1/models", headers=headers, timeout=15).status_code
        break
    except requests.RequestException as e:
        print(f"External check attempt {attempt+1}: waiting for tunnel DNS...")
        time.sleep(10)
print("External check:", status if status else "not resolved yet from Kaggle, test from your laptop")
config = f"""
========== DEEPSEEK HARNESS CONFIG ==========
Provider ID : kaggle-qwen
Base URL    : {url}/v1
Protocol    : openai-completions
API key     : {API_KEY}
Model ID    : qwen4-unbound
=============================================
Update Base URL + API key in Harness. Keep Kaggle session running.
"""
print(config)
open("/kaggle/working/harness-config.txt", "w").write(config)
