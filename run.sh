#!/bin/bash
# Next pod entrypoint.
# Set the pod env HF_TOKEN={{ RUNPOD_SECRET_hf-token }} so the value is substituted at boot
# and never written into this file.
set -euo pipefail
cd /workspace/varloop
mkdir -p src
tar --no-same-owner --warning=no-unknown-keyword -xzf src.tgz -C src
cd src
RUN_ID=$(date -u +%Y%m%dT%H%M%SZ)
RUN=/workspace/varloop/runs/$RUN_ID
mkdir -p "$RUN/logs" "$RUN/results"
ln -sfn "$RUN" /workspace/varloop/latest
exec > >(tee -a "$RUN/logs/run.log") 2>&1

echo "RUN_ID=$RUN_ID"
date -u
echo "POD_ID=${RUNPOD_POD_ID:-unknown}"
if [ -z "${HF_TOKEN:-}" ]; then
  echo "HF_TOKEN is empty. Refusing to call Hugging Face anonymously."
  exit 1
fi
echo "HF_TOKEN is set"
export HF_HUB_DISABLE_TELEMETRY=1

python3 - << 'PY'
import json, platform, torch
from pathlib import Path
info = {
    "utc": __import__("datetime").datetime.utcnow().isoformat() + "Z",
    "python": platform.python_version(),
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "hf_token_set": True,
}
print("ENV_BEFORE", json.dumps(info))
Path("/workspace/varloop/latest/logs/env_before.json").write_text(json.dumps(info, indent=2))
if not torch.cuda.is_available():
    raise SystemExit("cuda unavailable before install")
PY

echo "=== PIP ==="
pip install --break-system-packages --upgrade-strategy only-if-needed "transformers>=5.24" accelerate scikit-learn
python3 - << 'PY'
import json, torch
from pathlib import Path
mods = {}
for name in ("torch", "transformers", "accelerate", "sklearn", "numpy"):
    mod = __import__(name)
    mods[name] = getattr(mod, "__version__", "?")
mods["cuda_available"] = bool(torch.cuda.is_available())
print("ENV_AFTER", json.dumps(mods))
Path("/workspace/varloop/latest/logs/env_after.json").write_text(json.dumps(mods, indent=2))
if not torch.cuda.is_available():
    raise SystemExit("cuda unavailable after install")
PY
pip freeze > "$RUN/logs/pip_freeze.txt"

echo "=== HASHES ==="
sha256sum run_experiment.py analyze.py make_dataset.py selftest.py data/dataset.jsonl | tee "$RUN/logs/code.sha256"

echo "=== SELFTEST ==="
python3 selftest.py "$RUN/selftest"
python3 analyze.py --results "$RUN/selftest" | tee "$RUN/logs/selftest_analyze.txt"

echo "=== PREFLIGHT ==="
python3 run_experiment.py --preflight --passes 1 2 3 4 5

echo "=== FULL ==="
python3 run_experiment.py --data data/dataset.jsonl --gen-n 40 --hook-check --passes 1 2 3 4 5 --out "$RUN/results"

echo "=== ANALYZE ==="
python3 analyze.py --results "$RUN/results" | tee "$RUN/logs/analyze.txt"
find "$RUN" -type f -print0 | sort -z | xargs -0 sha256sum > "$RUN/logs/manifest.sha256"
echo RUN_COMPLETE
date -u
