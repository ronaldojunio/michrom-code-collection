#!/bin/bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
spec=$1
dest=$2
first=$3
last=$4
smoke=$5
replica=$((first + SLURM_PROCID))
if (( replica > last )); then
    exit 0
fi
folder="$dest/replica_$(printf '%02d' "$replica")"
mkdir -p "$folder"
if [[ -f "$folder/metadata.json" ]]; then
    python -c 'import json,sys; actual=json.load(open(sys.argv[1]))["smoke"]; expected=sys.argv[2]=="1"; assert actual==expected, "Smoke/production collision"' "$folder/metadata.json" "$smoke"
    exit 0
fi
exec >"$folder/run.log" 2>&1
gpu=${SLURM_LOCALID:?SLURM_LOCALID is required}
export OPENMM_PLATFORM=HIP
printf 'replica=%s host=%s localid=%s step_gpus=%s ROCR_VISIBLE_DEVICES=%s HIP_VISIBLE_DEVICES=%s CUDA_VISIBLE_DEVICES=%s\n' \
    "$replica" "$(hostname)" "$gpu" "${SLURM_STEP_GPUS:-unset}" \
    "${ROCR_VISIBLE_DEVICES:-unset}" "${HIP_VISIBLE_DEVICES:-unset}" "${CUDA_VISIBLE_DEVICES:-unset}"
args=(python -u "$ROOT/simulate.py" "$spec" "$replica" --gpu "$gpu")
if [[ "$smoke" == 1 ]]; then
    args+=(--smoke)
fi
exec "${args[@]}"
