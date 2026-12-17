# ============================================================
# QWEN4 KAGGLE BOOTSTRAP - ONE CELL DOES EVERYTHING
# 1) unpacks saved llama.cpp binary, or builds it once (~40 min)
#    and saves llama-bin.tgz if no saved binary is attached
# 2) downloads model if missing (~5.5 min first time per session)
# 3) starts llama-server (128K ctx, MTP n-max 3, API key)
#    128K is the default since 17 Dec 2026: a long DeepSeek Harness
#    session hit 67,663 tokens and died against the old 64K limit
#    ("Stream ended without finish_reason"). Only 10 of 40 layers
#    keep a KV cache, so 128K costs ~1.34GB total at q8_0, split
#    across both T4s. No restart-128k cell needed after this.
# 4) starts Cloudflare tunnel
# 5) prints DeepSeek Harness config
# Binary lookup order: attached llama-bin.tgz (Kaggle dataset Input),
# then the prebuilt tarball from this repo's GitHub release, then a
# 40-min source build as last resort. Note: Kaggle Quick Save does
# NOT persist /kaggle/working files, and attaching this notebook as
# Input does not mount its output files. To persist your own build,
# download llama-bin.tgz and upload it as a Kaggle dataset.
# ============================================================
import subprocess, time, requests, secrets, re, os, glob, tarfile, signal

os.makedirs("/kaggle/temp", exist_ok=True)

# ---------- 1. binary ----------
BIN_DIR = "/kaggle/temp/llama-bin"
SERVER = f"{BIN_DIR}/llama-server"
def build_binary():
    # First run / lost binary: build once in this session, save the
    # tarball to /kaggle/working, and keep going. No manual steps.
    # The user must still click Save Version before stopping, or the
    # tarball dies with the session and this rebuilds next time.
    if subprocess.run(["which", "nvcc"], capture_output=True).returncode != 0:
        raise RuntimeError("CUDA toolkit (nvcc) not found: this session has no GPU. Set Accelerator to GPU T4 x2 in the right panel (Session options), confirm the session restart, then rerun this cell.")
    print("No usable llama-bin.tgz attached. Building llama.cpp from "
          "source, about 40 minutes. No live progress, that is normal.")
    if not os.path.isdir("/kaggle/temp/llama.cpp/.git"):
        subprocess.run(["git", "clone", "https://github.com/ggml-org/llama.cpp",
                        "/kaggle/temp/llama.cpp"], check=True)
    subprocess.run(["cmake", "-S", "/kaggle/temp/llama.cpp",
                    "-B", "/kaggle/temp/llama.cpp/build",
                    "-DGGML_CUDA=ON", "-DGGML_CUDA_NO_VMM=ON",
                    "-DCMAKE_CUDA_ARCHITECTURES=75",
                    "-DCMAKE_BUILD_TYPE=Release"], check=True)
    subprocess.run(["cmake", "--build", "/kaggle/temp/llama.cpp/build",
                    "--config", "Release", "-j4",
                    "--target", "llama-server", "llama-cli"], check=True)
    os.makedirs("/kaggle/working", exist_ok=True)
    subprocess.run(["tar", "-czf", "/kaggle/working/llama-bin.tgz",
                    "-C", "/kaggle/temp/llama.cpp/build", "bin"], check=True)
    size_mb = os.path.getsize("/kaggle/working/llama-bin.tgz") / 1e6
    print(f"Saved /kaggle/working/llama-bin.tgz ({size_mb:.0f}MB, expect ~66MB). "
          "Before stopping: download llama-bin.tgz from the Output panel "
          "and upload it as a Kaggle dataset (Input > Upload > New Dataset), "
          "then keep that dataset attached to skip the build next time. "
          "Quick Save does not persist working files.")
    os.makedirs(BIN_DIR, exist_ok=True)
    subprocess.run(f"cp -r /kaggle/temp/llama.cpp/build/bin/* {BIN_DIR}/ && chmod +x {BIN_DIR}/*",
                   shell=True, check=True)

if not os.path.exists(SERVER):
    candidates = [p for p in glob.glob("/kaggle/input/**/llama-bin.tgz", recursive=True) +
                  (["/kaggle/working/llama-bin.tgz"] if os.path.exists("/kaggle/working/llama-bin.tgz") else [])
                  if os.path.getsize(p) >= 1_000_000]
    if candidates:
        print("Unpacking binary from", candidates[0])
        os.makedirs(BIN_DIR, exist_ok=True)
        with tarfile.open(candidates[0]) as tf:
            tf.extractall("/kaggle/temp/_bin_extract")
        # tgz contains bin/ folder
        subprocess.run(f"cp -r /kaggle/temp/_bin_extract/bin/* {BIN_DIR}/ && chmod +x {BIN_DIR}/*", shell=True, check=True)
    else:
        # No attached tarball: download the prebuilt binary from this
        # repo's GitHub release (built for Kaggle T4, sm_75). Falls
        # back to the 40-min source build if the download fails.
        try:
            url = ("https://github.com/areyypriyanshu/kaggle-qwen-setup/"
                   "releases/download/llama-bin-v1/llama-bin.tgz")
            print("No usable llama-bin.tgz attached. Downloading "
                  "prebuilt binary from GitHub release...")
            subprocess.run(["wget", "-q", url, "-O",
                            "/kaggle/temp/llama-bin.tgz"], check=True)
            if os.path.getsize("/kaggle/temp/llama-bin.tgz") < 1_000_000:
                raise RuntimeError("Downloaded tarball is too small")
            os.makedirs(BIN_DIR, exist_ok=True)
            with tarfile.open("/kaggle/temp/llama-bin.tgz") as tf:
                tf.extractall("/kaggle/temp/_bin_extract")
            subprocess.run(f"cp -r /kaggle/temp/_bin_extract/bin/* {BIN_DIR}/ && chmod +x {BIN_DIR}/*",
                           shell=True, check=True)
            print("Prebuilt binary downloaded and unpacked")
        except Exception as error:
            print("Prebuilt download failed:", error)
            build_binary()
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
       "-c", "131072", "-np", "1", "-b", "4096", "-ub", "1024", "-t", "4",
       "-fa", "on", "--jinja",
       "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--cache-prompt",
       "--load-mode", "mmap", "--lazy-mode", "on",
       "-ot", "per_layer_token_embd=CPU",
       "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
       "--temp", "0.7", "--top-p", "0.95", "--top-k", "20",
       "--alias", "qwen4-unbound", "--api-key", API_KEY,
       "--host", "127.0.0.1", "--port", "8080"]
env = dict(os.environ, LD_LIBRARY_PATH=BIN_DIR + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
proc = subprocess.Popen(cmd, stdout=LOG, stderr=subprocess.STDOUT, env=env)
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


# ---------- 3b. keepalive proxy ----------
# DSH sends a ~15k-token prompt; prefill is ~75s of silence before
# the first token and llama-server sends no bytes during prefill.
# Free tunnels kill silent connections after ~20-30s (DSH:
# UND_ERR_SOCKET, server log: "cancel task", seen 16 Dec 2026).
# This proxy on 8081 sends SSE ": keepalive" comments every 10s
# during prefill. Tunnels point at 8081, never directly at 8080.
PROXY_CODE = r'''
import http.client, json, os, queue, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = ("127.0.0.1", int(os.environ.get("UPSTREAM_PORT", "8080")))
KEEPALIVE = float(os.environ.get("KEEPALIVE_SECS", "10"))

class Proxy(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _chunk(self, data):
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        self.wfile.flush()

    def _handle(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        streaming = False
        if body:
            try:
                streaming = bool(json.loads(body).get("stream"))
            except Exception:
                pass
        headers = {k: v for k, v in self.headers.items()
                   if k.lower() not in ("host", "content-length",
                                        "connection", "accept-encoding")}
        q = queue.Queue()

        def fetch():
            try:
                conn = http.client.HTTPConnection(*UPSTREAM, timeout=3600)
                conn.request(self.command, self.path, body=body, headers=headers)
                resp = conn.getresponse()
                q.put(("head", resp.status, resp.getheaders()))
                while True:
                    chunk = resp.read1(8192)
                    if not chunk:
                        break
                    q.put(("data", chunk))
                q.put(("end", None))
            except Exception as e:
                q.put(("error", repr(e)))

        threading.Thread(target=fetch, daemon=True).start()

        if streaming:
            # Headers now, SSE comment every KEEPALIVE secs until the
            # first real token. SSE parsers ignore ":" comment lines.
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            while True:
                try:
                    item = q.get(timeout=KEEPALIVE)
                except queue.Empty:
                    self._chunk(b": keepalive\n\n")
                    continue
                if item[0] == "data":
                    self._chunk(item[1])
                elif item[0] == "error":
                    self._chunk(b'data: {"error":{"message":"upstream error"}}\n\n')
                    break
                elif item[0] == "end":
                    break
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        else:
            head = q.get()
            if head[0] == "error":
                payload = json.dumps({"error": {"message": head[1]}}).encode()
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            _, status, resp_headers = head
            self.send_response(status)
            for k, v in resp_headers:
                if k.lower() not in ("transfer-encoding", "content-length",
                                     "connection"):
                    self.send_header(k, v)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            while True:
                item = q.get()
                if item[0] == "data":
                    self._chunk(item[1])
                elif item[0] in ("end", "error"):
                    break
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

    do_GET = do_POST = do_PUT = do_DELETE = _handle

    def log_message(self, *args):
        pass

ThreadingHTTPServer(("127.0.0.1", int(os.environ.get("PROXY_PORT", "8081"))),
                    Proxy).serve_forever()
'''
open("/kaggle/temp/keepalive_proxy.py", "w").write(PROXY_CODE)
subprocess.run(["pkill", "-f", "keepalive_proxy"], check=False)
time.sleep(1)
subprocess.Popen(["python3", "/kaggle/temp/keepalive_proxy.py"],
                 stdout=open("/kaggle/temp/proxy.log", "w"),
                 stderr=subprocess.STDOUT)
time.sleep(2)
print("Keepalive proxy on 8081")

# ---------- 4. tunnel ----------
if not os.path.exists("/kaggle/temp/cloudflared"):
    subprocess.run(["wget", "-q",
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
        "-O", "/kaggle/temp/cloudflared"], check=True)
    subprocess.run(["chmod", "+x", "/kaggle/temp/cloudflared"], check=True)
# Quick tunnels are rate-limited (429) on Kaggle's shared egress IP.
# Retry the tunnel only; the server above stays running throughout.
url = None
for attempt in range(5):
    print(f"Tunnel attempt {attempt + 1}/5...")
    TLOG = open("/kaggle/temp/cloudflared.log", "w")
    tunnel_proc = subprocess.Popen(["/kaggle/temp/cloudflared", "tunnel", "--protocol", "http2", "--url", "http://127.0.0.1:8081"],
                                   stdout=TLOG, stderr=subprocess.STDOUT)
    for i in range(30):
        time.sleep(2)
        log_text = open("/kaggle/temp/cloudflared.log").read()
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", log_text)
        if m and "Registered tunnel connection" in log_text:
            url = m.group(0); break
        if "429" in log_text:
            break
    if url:
        break
    tunnel_proc.terminate()
    if attempt < 4:
        print("Tunnel rate-limited (429), waiting 45 seconds...")
        time.sleep(45)
if not url:
    # Cloudflare quick tunnels sometimes register but never route
    # (seen 16 Dec 2026). Fall back to localhost.run over SSH.
    print("Cloudflare tunnel unreachable, falling back to localhost.run...")
    subprocess.run(["pkill", "-f", "cloudflared"], check=False)
    LLOG = open("/kaggle/temp/tunnel.log", "w")
    subprocess.Popen(["ssh", "-o", "StrictHostKeyChecking=no",
                      "-o", "ServerAliveInterval=30",
                      "-R", "80:127.0.0.1:8081", "nokey@localhost.run"],
                     stdout=LLOG, stderr=subprocess.STDOUT)
    for i in range(30):
        time.sleep(2)
        m = re.search(r"https://[a-z0-9.-]+\.lhr\.life",
                      open("/kaggle/temp/tunnel.log").read())
        if m:
            url = m.group(0); break
if not url:
    raise RuntimeError("Both tunnels failed. Server is still running: wait 10 minutes and rerun this cell, it will reuse the binary and model.")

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
Context     : 131072 (set model context window to 128K in Harness)
=============================================
Update Base URL + API key in Harness. Keep Kaggle session running.
"""
print(config)
open("/kaggle/working/harness-config.txt", "w").write(config)
