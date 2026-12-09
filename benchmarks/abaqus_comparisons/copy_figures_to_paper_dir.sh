#!/usr/bin/env bash
# Copy generated benchmark PNG and PDF figures from output/abaqus_comparisons/
# to ../paper/figures/scaling/benchmarks/ (relative to repo root).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SRC_DIR="${REPO_ROOT}/output/abaqus_comparisons"
DST_DIR="${REPO_ROOT}/paper/figures/scaling_benchmarks"

mkdir -p "${DST_DIR}"

shopt -s nullglob
files=("${SRC_DIR}"/*.png "${SRC_DIR}"/*.pdf)

if (( ${#files[@]} == 0 )); then
  echo "No .png or .pdf files found in ${SRC_DIR}" >&2
  exit 1
fi

for f in "${files[@]}"; do
  cp -v "${f}" "${DST_DIR}/"
done

echo "Copied ${#files[@]} file(s) to ${DST_DIR}"