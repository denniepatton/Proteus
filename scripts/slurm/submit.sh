#!/bin/bash
# Submit Proteus GPU jobs to SLURM.
#
#   scripts/slurm/submit.sh train      EXPERIMENT [FOLD ...]   # one job per CV fold (default: all folds 1-5)
#   scripts/slurm/submit.sh train-full EXPERIMENT
#   scripts/slurm/submit.sh diagnose   EXPERIMENT FOLD [FOLD ...]   # diagnostics of trained folds, one job each
#   scripts/slurm/submit.sh predict    MODEL OUT_BASE DATASET [DATASET ...]  # writes OUT_BASE/<DATASET>/
#
# Required environment: ACCOUNT, PARTITION. Optional: GPU (default 1),
# TIME_LIMIT (default 24:00:00), CPUS_PER_TASK (default 8), PROTEUS_PYTHON
# (interpreter with Proteus installed; default: python on PATH).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

: "${ACCOUNT:?Set ACCOUNT to your SLURM account}"
: "${PARTITION:?Set PARTITION to a GPU partition}"
GPU="${GPU:-1}"
TIME_LIMIT="${TIME_LIMIT:-24:00:00}"
CPUS_PER_TASK="${CPUS_PER_TASK:-8}"
PROTEUS_PYTHON="${PROTEUS_PYTHON:-python}"
mkdir -p logs

submit() {
    local job_name=$1
    shift
    sbatch --job-name="${job_name}" --output="logs/%x_%j.out" --error="logs/%x_%j.err" \
        --account="${ACCOUNT}" --partition="${PARTITION}" --gpus="${GPU}" \
        --cpus-per-task="${CPUS_PER_TASK}" --time="${TIME_LIMIT}" \
        --wrap="${PROTEUS_PYTHON} -m proteus $*"
}

command=${1:?usage: submit.sh train|train-full|diagnose|predict ...}
shift
case "${command}" in
    train)
        experiment=${1:?usage: submit.sh train EXPERIMENT [FOLD ...]}
        shift
        if [[ $# -eq 0 ]]; then set -- 1 2 3 4 5; fi
        for fold in "$@"; do
            submit "$(basename "${experiment}" .yaml)_F${fold}" train "${experiment}" --fold "${fold}"
        done
        ;;
    train-full)
        experiment=${1:?usage: submit.sh train-full EXPERIMENT}
        submit "$(basename "${experiment}" .yaml)_full" train-full "${experiment}"
        ;;
    diagnose)
        experiment=${1:?usage: submit.sh diagnose EXPERIMENT FOLD [FOLD ...]}
        shift
        [[ $# -gt 0 ]] || { echo "Give at least one fold." >&2; exit 1; }
        for fold in "$@"; do
            submit "$(basename "${experiment}" .yaml)_diagnose_F${fold}" diagnose "${experiment}" --fold "${fold}"
        done
        ;;
    predict)
        model=${1:?usage: submit.sh predict MODEL OUT_BASE DATASET [DATASET ...]}
        out_base=${2:?usage: submit.sh predict MODEL OUT_BASE DATASET [DATASET ...]}
        shift 2
        [[ $# -gt 0 ]] || { echo "Give at least one dataset." >&2; exit 1; }
        for dataset in "$@"; do
            submit "predict_${dataset}" predict --model "${model}" --dataset "${dataset}" --out "${out_base}/${dataset}"
        done
        ;;
    *)
        echo "Unknown command: ${command} (expected train, train-full, diagnose or predict)" >&2
        exit 1
        ;;
esac
