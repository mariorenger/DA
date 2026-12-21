#!/usr/bin/env bash
# Push notebooks/ecav_pilot_kaggle.ipynb to Kaggle 2xT4 (NvidiaTeslaT4) as a private GPU kernel.
# Token MUST be provided via environment variable KAGGLE_API_TOKEN (never written to files).
# Usage:
#   KAGGLE_API_TOKEN=... KAGGLE_USERNAME=m81extend SLOT=a bash kaggle/push_ecav_pilot.sh
set -euo pipefail
: "${KAGGLE_API_TOKEN:?Set KAGGLE_API_TOKEN via environment variable}"
SLOT="${SLOT:-a}"
SLUG="ecav-pilot-${SLOT}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
KAGGLE_BIN="${KAGGLE_BIN:-$(command -v kaggle || echo /home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6df21230-df9c-45d3-8448-b053e2ac6beb/scratch/venv/bin/kaggle)}"

KAGGLE_USERNAME="${KAGGLE_USERNAME:-$("$KAGGLE_BIN" kernels list --mine --page-size 1 2>/dev/null | awk 'NR==3{split($1,a,"/"); print a[1]}')}"
WORK="$(mktemp -d)"
python3 "$ROOT/tools/ecav/build_pilot_notebook.py" --out "$WORK/ecav_pilot_kaggle.ipynb"
cat > "$WORK/kernel-metadata.json" <<JSON
{
  "id": "$KAGGLE_USERNAME/$SLUG",
  "title": "$SLUG",
  "code_file": "ecav_pilot_kaggle.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "machine_shape": "NvidiaTeslaT4",
  "dataset_sources": [],
  "competition_sources": [],
  "kernel_sources": []
}
JSON
"$KAGGLE_BIN" kernels push -p "$WORK"
echo "Pushed $KAGGLE_USERNAME/$SLUG successfully."
