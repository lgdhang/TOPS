#!/bin/bash
# Download the art-Inception weights used by the ArtFID metric.
#
# ArtFID (Wright & Ommer, CVPR 2022) computes the Frechet distance with an Inception
# network fine-tuned on art images.  The weights are distributed as
# `art_inception.pth` in the Hugging Face repository `matthias-wright/art_inception`.
# The file is not redistributed with this release.
#
# Usage:  bash download_art_inception.sh [target_dir]
set -eu

TARGET="${1:-$(dirname "$0")}"
mkdir -p "$TARGET"
OUT="$TARGET/art_inception.pth"

if [ -f "$OUT" ]; then
  echo "already present: $OUT"
  exit 0
fi

# HF_ENDPOINT can be set to a mirror if huggingface.co is not reachable, e.g.
#   export HF_ENDPOINT=https://hf-mirror.com
BASE="${HF_ENDPOINT:-https://huggingface.co}"
URL="$BASE/matthias-wright/art_inception/resolve/main/art_inception.pth"

echo "downloading $URL"
if command -v curl >/dev/null 2>&1; then
  curl -4 -L --fail -o "$OUT" "$URL"
elif command -v wget >/dev/null 2>&1; then
  wget -O "$OUT" "$URL"
else
  echo "neither curl nor wget is available; download the file manually to $OUT"
  exit 1
fi
ls -l "$OUT"
echo "done"
