"""Runs inside the Colab kernel (via `colab exec -f`): unpack code, install, start the
model server and a Cloudflare quick tunnel, then print `URL=<public url>`.
Idempotent: kills a previous server/tunnel first. Used by deploy_colab_server.sh."""

import os
import re
import shutil
import subprocess
import sys
import tarfile
import time

ROOT = "/content/chartlens"

token = open("/content/chartlens.env").read().strip()

subprocess.run(["pkill", "-f", "chartlens.serve"], check=False)
subprocess.run(["pkill", "-f", "cloudflared tunnel"], check=False)
shutil.rmtree(ROOT, ignore_errors=True)
with tarfile.open("/content/chartlens.tar.gz") as tar:
    tar.extractall(ROOT, filter="data")

print("Installing...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", ".[serve,dev]"], cwd=ROOT, check=True)
subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, check=True)

env = {**os.environ, "CHARTLENS_TOKEN": token}
subprocess.Popen(
    [sys.executable, "-m", "chartlens.serve", "--port", "8000"], cwd=ROOT, env=env,
    stdout=open("/content/server.log", "w"), stderr=subprocess.STDOUT, start_new_session=True,
)

if not os.path.exists("/content/cloudflared"):
    subprocess.run(["wget", "-q", "-O", "/content/cloudflared",
                    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"], check=True)
    os.chmod("/content/cloudflared", 0o755)
subprocess.Popen(
    ["/content/cloudflared", "tunnel", "--url", "http://localhost:8000", "--no-autoupdate"],
    stdout=open("/content/tunnel.log", "w"), stderr=subprocess.STDOUT, start_new_session=True,
)
for _ in range(90):
    match = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open("/content/tunnel.log").read())
    if match:
        print(f"URL={match.group(0)}", flush=True)
        break
    time.sleep(1)
else:
    print(open("/content/tunnel.log").read()[-2000:])
    raise RuntimeError("tunnel did not start")
