#!/usr/bin/env bash
# Validate a built perftest without allocating GPU buffers or making connections.
set -euo pipefail
source_dir=${1:?source directory required}
run=${2:?result directory required}
cd "$source_dir"
[[ -x ./ib_write_bw ]] || { echo 'Built ib_write_bw is missing or not executable'; exit 2; }
cp config.h "$run/perftest.config.h"
if [[ -f config.log ]]; then cp config.log "$run/perftest.config.log"; fi
ldd ./ib_write_bw > "$run/perftest.ldd.txt" 2>&1 || true
for feature in HAVE_CUDA HAVE_CUDA_DMABUF; do
  if ! grep -Eq "^#define[[:space:]]+$feature[[:space:]]+1([[:space:]]|$)" config.h; then
    echo "Required perftest feature missing: $feature; inspect perftest.config.log" >&2
    exit 2
  fi
done
# This upstream version returns FAILURE (1) even for a normal --help request.
help_exit=0
./ib_write_bw --help > "$run/perftest.help.txt" 2>&1 || help_exit=$?
printf '%s\n' "$help_exit" > "$run/perftest.help.exit.txt"
if [[ $help_exit != 0 && $help_exit != 1 ]]; then
  echo "Perftest help failed unexpectedly (exit=$help_exit)" >&2
  tail -n 20 "$run/perftest.help.txt" >&2
  exit 2
fi
for flag in '--use_cuda=' '--use_cuda_dmabuf'; do
  if ! grep -Fq -- "$flag" "$run/perftest.help.txt"; then
    echo "Required perftest option missing: $flag (help exit=$help_exit)" >&2
    tail -n 20 "$run/perftest.help.txt" >&2
    exit 2
  fi
done
echo "Perftest capability check passed (help exit=$help_exit; CUDA and DMA-BUF present)"
