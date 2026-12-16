#!/usr/bin/env bash
# TDS v14 sweep (settled model; balanced GVW-CRPS selection): coordinated 5-fold trials on up to 10 concurrent GPUs, without
# intermediate pruning (in the v11 sweep the trials that finished best had the
# worst validation scores at epochs 15 and 30). GPUS lists the GPU classes in
# preference order as PARTITION/GRES/COUNT; a job pending over 45 min on one
# class moves to the next, and the first is retried 3 h later. The 12 h limit covers a
# 60-epoch fold on an RTX 2080 Ti (about 4.6 h of training and validation plus preloading);
# a fold that times out fails its whole trial. Run inside tmux/screen on a
# login node; rerun the same command to resume after an interruption. Nodes in
# logs/slurm_bad_nodes.txt are never used, and failing nodes are added to it.
# Extra arguments go to tune_pool.py, e.g. `--total-trials 36`.
#
#   ACCOUNT=<account> GPUS=<partition>/<gres>/<count>[,...] ./scripts/slurm/tune_tds.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

: "${ACCOUNT:?Set ACCOUNT to your SLURM account}"
: "${GPUS:?Set GPUS to PARTITION/GRES/COUNT[,...], e.g. gpu/a40:1/10}"
PROTEUS_PYTHON="${PROTEUS_PYTHON:-python}"

if [[ ! -s data/TDS_sample-splits.tsv ]]; then
    echo "Missing frozen split data/TDS_sample-splits.tsv; restore the approved split before tuning." >&2
    exit 1
fi

exec "${PROTEUS_PYTHON}" scripts/slurm/tune_pool.py \
    --experiment configs/experiments/TDS_tuning/tds-v14_sweep.yaml \
    --account "${ACCOUNT}" \
    --gpus "${GPUS}" \
    --no-prune \
    --max-jobs "${MAX_JOBS:-10}" \
    --mem "${MEM:-160G}" \
    --time "${TIME_LIMIT:-12:00:00}" \
    "$@"
