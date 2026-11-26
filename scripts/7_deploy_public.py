import subprocess
import time
import requests
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CLOUDFLARED_EXE = BASE_DIR / "cloudflared.exe"

print("="*70)
print("PHASE 7: PUBLIC DEMO DEPLOYMENT VIA CLOUDFLARE TUNNEL")
print("="*70)

# Check if local server is active
server_active = False
try:
    r = requests.get("http://127.0.0.1:8000/health", timeout=2)
    if r.status_code == 200:
        server_active = True
        print("[OK] Local FastAPI server is already running on port 8000.")
except Exception:
    pass

if not server_active:
    print("[*] Starting local Uvicorn backend server on port 8000...")
    subprocess.Popen(
        [r".\.venv\Scripts\uvicorn.exe", "api:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(BASE_DIR)
    )
    time.sleep(6)

print("[*] Launching Cloudflare Tunnel...")
tunnel_proc = subprocess.Popen(
    [str(CLOUDFLARED_EXE), "tunnel", "--url", "http://127.0.0.1:8000"],
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
    encoding="utf-8",
    errors="replace"
)

public_url = None
start_time = time.time()
print("[*] Establishing secure public HTTPS tunnel...")

while time.time() - start_time < 30:
    line = tunnel_proc.stderr.readline()
    if not line:
        time.sleep(0.1)
        continue
    # Filter for the assigned unique tunnel domain, ignoring api.trycloudflare.com
    if "trycloudflare.com" in line and "api.trycloudflare.com" not in line:
        matches = re.findall(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
        for m in matches:
            if "api.trycloudflare.com" not in m:
                public_url = m
                break
        if public_url:
            break

if public_url:
    print("\n" + "="*70)
    print("🚀 YOUR SER SYSTEM IS LIVE PUBLICLY ON THE INTERNET!")
    print("="*70)
    print(f"Public Web Dashboard: {public_url}/")
    print(f"Public Swagger Docs : {public_url}/docs")
    print(f"Public Prediction   : {public_url}/predict")
    print("="*70)
    print("Anyone on any phone or laptop can now test your Speech Emotion model!")
    print("\nKeep this script running during your viva/demo presentation.")
    print("Press Ctrl + C to close the tunnel when finished.\n")
    try:
        tunnel_proc.wait()
    except KeyboardInterrupt:
        print("\n[*] Shutting down tunnel...")
        tunnel_proc.terminate()
else:
    print("[!] Could not capture public tunnel URL. Check your internet connection.")
