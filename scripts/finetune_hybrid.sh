#!/usr/bin/env bash
# Run from a checkout next to the Tyci training environment and data directories.
set -euo pipefail
cd "$(dirname "$0")/.."
source ../trening/.venv/bin/activate
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 NCCL_P2P_LEVEL=SYS NCCL_SHM_DISABLE=1 NCCL_CUMEM_HOST_ENABLE=0
ann=../dane/tyci_full_annotations_v1
source_ckpt=../modele/mikolai_mikroskopijny_bs64_20261222_051148/step-00150000.pt
taps=${FIR_TAPS:-129}
if [[ $# -eq 0 ]]; then
    out="../modele/mikroskopijny_v02_fir${taps}_$(date +%Y%m%d_%H%M%S)"
    test -s "$source_ckpt" || { echo "Brak $source_ckpt" >&2; exit 1; }
    start=(--init-hybrid "$source_ckpt" --fir-taps "$taps")
elif [[ $# -eq 1 && -s "$1/last.pt" ]]; then
    out=$1
    start=(--resume "$out/last.pt")
else
    echo "Użycie: bash scripts/finetune_hybrid.sh [katalog_wznowienia]" >&2
    exit 1
fi

echo "Katalog treningu: $out"
torchrun --standalone --nproc_per_node=8 --tee 3 --log-dir "${out}_logs" \
    -m mikroskopijny.train "${start[@]}" \
    --train "$ann/train.tyci100k.jsonl" --validation "$ann/validation.tyci100k.jsonl" \
    --pack ../dane/tyci_full_pack_v1 --opus-batch-size 1024 \
    --output "$out" --device cuda --bf16 --gpu-crops --fused-adamw --no-fused-harmonics \
    --steps 180000 --max-batch 64 --batch-frames 40000 --crop 128 --seed 42 \
    --learning-rate 0.0002 --lr-schedule constant --ema 0.999 \
    --gan-start 153001 --critic-lr 0.0001 \
    --log-every 50 --save-every 1000 --keep-every 5000 \
    --sample-every 10000 --validation-batches 16 \
    --prompt "Wypad na plażę. Na plaży są same parawany, bez ludzi. Morze jest bardzo niespokojne i fale są ogromne." \
    --wandb mikolai --wandb-name "$(basename "$out")"
