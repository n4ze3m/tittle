#!/usr/bin/env bash
# Writes the model card with the checksums of the release files filled in:
#   bash scripts/model_card.sh weights > weights/README.md
set -euo pipefail
sum() { shasum -a 256 "$1" | cut -d' ' -f1; }
sed -e "s/SHA_PT/$(sum "$1/tittle.pt")/" -e "s/SHA_ONNX/$(sum "$1/onnx/model.onnx")/" "$(dirname "$0")/../docs/model-card/README.md"
