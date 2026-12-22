#!/usr/bin/env bash
# Run in the training environment on rigga after the last checkpoint has landed.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

if [[ $# -eq 0 ]]; then
    shopt -s nullglob
    runs=(../modele/*mikroskopijny*/step-00150000.pt)
    if (( ${#runs[@]} != 1 )); then
        printf 'Znaleziono %s checkpointów 150k. Podaj katalog treningu po zakończeniu zapisu.\n' "${#runs[@]}" >&2
        if (( ${#runs[@]} )); then printf '%s\n' "${runs[@]}" >&2; fi
        exit 1
    fi
    run=$(dirname "${runs[0]}")
else
    run=$1
fi

python -m mikroskopijny.release --run "$run" \
    --steps 120000 130000 140000 150000 \
    --output "${2:-../syntezy/mikroskopijny_150k}"
