#!/usr/bin/env bash
# Production v12 sweep (settled model; balanced GVW-CRPS selection): leave-one-cohort-out trials over every labelled sample on
# up to 10 concurrent GPUs, without intermediate pruning; GPUS lists the GPU
# classes in preference order (see tune_tds.sh). Folds train on up to ~225 preloaded
# samples, hence 256 GB per job; the 16 h limit leaves room for a 60-epoch fold on an RTX 2080 Ti.
# The existing frozen split TSV is required and is never regenerated here.
# Run inside tmux/screen on a login node;
# rerun to resume. Extra arguments go to tune_pool.py.
#
#   ACCOUNT=<account> GPUS=<partition>/<gres>/<count>[,...] ./scripts/slurm/tune_production.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

: "${ACCOUNT:?Set ACCOUNT to your SLURM account}"
: "${GPUS:?Set GPUS to PARTITION/GRES/COUNT[,...], e.g. gpu/a40:1/10}"
PROTEUS_PYTHON="${PROTEUS_PYTHON:-python}"
SPLITS=data/Production_sample-splits.tsv

if [[ ! -s "${SPLITS}" ]]; then
    echo "Missing frozen split ${SPLITS}; restore the approved split before tuning." >&2
    exit 1
fi

exec "${PROTEUS_PYTHON}" scripts/slurm/tune_pool.py \
    --experiment configs/experiments/Production_tuning/production-v12_sweep.yaml \
    --account "${ACCOUNT}" \
    --gpus "${GPUS}" \
    --no-prune \
    --max-jobs "${MAX_JOBS:-10}" \
    --mem "${MEM:-256G}" \
    --time "${TIME_LIMIT:-16:00:00}" \
    "$@"
