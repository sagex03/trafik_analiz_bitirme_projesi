#!/usr/bin/env bash
set -euo pipefail
traffic_project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$traffic_project_dir"
if [[ ! -x .venv/bin/python ]]; then
  echo "Projenin .venv ortamı bulunamadı. README.md içindeki ortam kontrolünü uygulayın."
  exit 1
fi
.venv/bin/python - <<'PY'
import importlib.util, shutil, sys, urllib.request
for name in ('streamlit','torch','ultralytics','cv2','numpy'):
    if importlib.util.find_spec(name) is None:
        sys.exit(f'Eksik paket: {name}. Otomatik kurulum yapılmadı; README.md dosyasına bakın.')
for name in ('ffmpeg','ffprobe'):
    if not shutil.which(name):sys.exit(f'Eksik araç: {name}. Otomatik kurulum yapılmadı.')
import torch
if not torch.cuda.is_available():sys.exit('GPU erişilemiyor. Analiz CPU üzerinde başlatılmadı.')
print('GPU:',torch.cuda.get_device_name(0))
PY
if .venv/bin/python - <<'PY'
import urllib.request,sys
try:
    with urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health',timeout=2) as response:
        ok=response.status==200 and response.read().strip()==b'ok'
except OSError:ok=False
sys.exit(0 if ok else 1)
PY
then
  echo "Uygulama zaten çalışıyor: http://127.0.0.1:8501/"
  exit 0
fi
exec .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
