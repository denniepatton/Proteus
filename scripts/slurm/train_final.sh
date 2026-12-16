#!/usr/bin/env bash
# Final fixed-hyperparameter runs of the TDS and production models. Each target
# submits its single-GPU SLURM job(s) and returns; nothing depends on this shell.
#
#   tds-cv                 5-fold CV of configs/experiments/tds.yaml, one job per
#                          fold (FOLDS="2 4" submits a subset)
#   tds-full               TDS release weights from every TDS sample
#   production-cv          leave-one-cohort-out CV of configs/experiments/production.yaml,
#                          one job per held-out patient cohort; each fold keeps
#                          the weights of a model that never saw its cohort
#                          (CV-fold_<k>/final_model.pt; PDX, synthetic admixtures
#                          and healthy donors stay in every fold)
#   production-full        production release weights from every cohort
#   all                    the four targets above
#
#   <ablation>-cv, <ablation>-full
#                          the same CV and full runs for each ablation of the TDS
#                          model (configs/experiments/<ablation>.yaml): tds-no-seq,
#                          tds-only-seq, tds-scalars-only, tds-signals-only,
#                          tds-signals-tss (inputs) and tds-point (deterministic head)
#   ablations              every ablation target
#
# Jobs preload their training samples (~0.77 GB each), which sets the memory
# defaults: 160G for a TDS fold, 192G for the full TDS set and 256G for the
# production folds and full set. MEM overrides all three.
# ACCOUNT, PARTITION and GRES (the sbatch --gpus request of one job) are
# required; TIME_LIMIT defaults to 12:00:00 and CPUS_PER_TASK to 8, and nodes
# listed in logs/slurm_bad_nodes.txt are excluded. A job lost to a node failure
# is resubmitted by naming its target again.
#
#   ACCOUNT=<account> PARTITION=<partition> GRES=<gres> ./scripts/slurm/train_final.sh all
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

TARGETS=(tds-cv tds-full production-cv production-full)
ABLATIONS=(tds-no-seq tds-only-seq tds-scalars-only tds-signals-only tds-signals-tss tds-point)
ABLATION_TARGETS=()
for ablation in "${ABLATIONS[@]}"; do
    ABLATION_TARGETS+=("${ablation}-cv" "${ablation}-full")
done
usage="usage: train_final.sh TARGET [TARGET ...]  (targets: ${TARGETS[*]} all ${ABLATION_TARGETS[*]} ablations)"

: "${ACCOUNT:?Set ACCOUNT to your SLURM account}"
: "${PARTITION:?Set PARTITION to a GPU partition}"
: "${GRES:?Set GRES to the sbatch --gpus request of one job, e.g. a40:1 or 1}"
PROTEUS_PYTHON="${PROTEUS_PYTHON:-python}"
TIME_LIMIT="${TIME_LIMIT:-12:00:00}"
CPUS_PER_TASK="${CPUS_PER_TASK:-8}"
BAD_NODES_FILE=logs/slurm_bad_nodes.txt
mkdir -p logs

EXCLUDE=""
if [[ -s "${BAD_NODES_FILE}" ]]; then
    EXCLUDE=$(sed -e 's/#.*//' "${BAD_NODES_FILE}" | awk 'NF {print $1}' | paste -sd, -)
fi

submit() {
    local job_name=$1 default_mem=$2
    shift 2
    local options=(
        --parsable --job-name="${job_name}" --output="logs/%x_%j.out" --error="logs/%x_%j.err"
        --account="${ACCOUNT}" --partition="${PARTITION}" --ntasks=1 --cpus-per-task="${CPUS_PER_TASK}"
        --mem="${MEM:-${default_mem}}" --gpus="${GRES}" --time="${TIME_LIMIT}"
    )
    if [[ -n "${EXCLUDE}" ]]; then
        options+=(--exclude="${EXCLUDE}")
    fi
    local job_id
    job_id=$(sbatch "${options[@]}" --wrap="env PYTHONUNBUFFERED=1 $(printf '%q ' "${PROTEUS_PYTHON}" -m proteus "$@")")
    echo "Submitted ${job_name} as job ${job_id%%;*}"
}

run_target() {
    case "$1" in
        production-cv)
            local fold
            for fold in ${FOLDS:-1 2 3 4 5}; do
                submit "proteus_production-model_F${fold}" 256G train configs/experiments/production.yaml --fold "${fold}"
            done
            ;;
        production-full)
            submit proteus_production-model_full 256G train-full configs/experiments/production.yaml
            ;;
        tds*-cv)
            local variant=${1%-cv} fold
            for fold in ${FOLDS:-1 2 3 4 5}; do
                submit "proteus_${variant}-model_F${fold}" 160G train "configs/experiments/${variant}.yaml" --fold "${fold}"
            done
            ;;
        tds*-full)
            local variant=${1%-full}
            submit "proteus_${variant}-model_full" 192G train-full "configs/experiments/${variant}.yaml"
            ;;
        all)
            local target
            for target in "${TARGETS[@]}"; do
                run_target "${target}"
            done
            ;;
        ablations)
            local target
            for target in "${ABLATION_TARGETS[@]}"; do
                run_target "${target}"
            done
            ;;
    esac
}

if [[ $# -eq 0 ]]; then
    echo "${usage}" >&2
    exit 1
fi
for requested in "$@"; do
    if [[ " ${TARGETS[*]} all ${ABLATION_TARGETS[*]} ablations " != *" ${requested} "* ]]; then
        echo "Unknown target: ${requested}" >&2
        echo "${usage}" >&2
        exit 1
    fi
done
for requested in "$@"; do
    run_target "${requested}"
done
