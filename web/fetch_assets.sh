#!/usr/bin/env bash
# Fetch the files the demo serves into public/assets (they are not stored in git).
#
#   bash fetch_assets.sh
#
# Downloads the ONNX model, the piece list and the special spellings from the Hugging
# Face repository. While the repository is private, the token of the logged-in Hugging
# Face user is used.
set -euo pipefail
cd "$(dirname "$0")"
BASE="https://huggingface.co/n4ze3m/tittle/resolve/main"
TOKEN_FILE="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
mkdir -p public/assets
get() {
  if [ -f "$TOKEN_FILE" ]; then
    curl -fsSL -H "Authorization: Bearer $(cat "$TOKEN_FILE")" -o "$2" "$BASE/$1"
  else
    curl -fsSL -o "$2" "$BASE/$1"
  fi
}
get onnx/model.onnx public/assets/model.onnx
get pieces.txt public/assets/pieces.txt
get spellings.json public/assets/spellings.json
ls -l public/assets
