#!/usr/bin/env bash
# Predictions of the released TDS model and its ablations for the manuscript
# analyses. Each target submits one single-GPU SLURM job that predicts every
# dataset in turn with one released model, and returns; nothing depends on
# this shell.
#
#   target             released model (trained_models/)   output (results_holdout/)
#   tds                manuscript_model                   BioDVN/<dataset>/
#   tds-no-seq         manuscript_model_no-seq            BioDVN_NoSeq/<dataset>/
#   tds-only-seq       manuscript_model_only-seq          BioDVN_OnlySeq/<dataset>/
#   tds-scalars-only   manuscript_model_scalars-only      BioDVN_ScalarsOnly/<dataset>/
#   tds-signals-only   manuscript_model_signals-only      BioDVN_SignalsOnly/<dataset>/
#   tds-signals-tss    manuscript_model_signals-tss       BioDVN_SignalsTSS/<dataset>/
#   tds-point          manuscript_model_point             BioDVN_Point/<dataset>/
#   all                every target above
#
# A released model is the full-training run of its experiment
# (results_training/proteus_<target>-model/full_train/final_model.pt and
# model_config.json) copied to trained_models/<name>.pt and <name>.json.
# Nothing is submitted unless every requested model is released.
#
# DATASETS defaults to every compiled dataset except PHT, the synthetic
# admixtures every TDS model trains on. PC-PDX and SCLC-PDX are predicted
# because their lines held out of TDS underlie PHS; samples a model trained on
# are predicted too, and the analyses take those from the cross-validation
# folds instead.
#
# One job holds every row of a dataset until it is written (PHA is the largest),
# which sets the memory default of 64G; MEM overrides it. ACCOUNT, PARTITION
# and GRES (the sbatch --gpus request of one job) are required; TIME_LIMIT
# defaults to 12:00:00 and CPUS_PER_TASK to 8, and nodes listed in
# logs/slurm_bad_nodes.txt are excluded.
#
#   ACCOUNT=<account> PARTITION=<partition> GRES=<gres> ./scripts/slurm/predict_final.sh all
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

TARGETS=(tds tds-no-seq tds-only-seq tds-scalars-only tds-signals-only tds-signals-tss tds-point)
usage="usage: [DATASETS=\"NAME ...\"] predict_final.sh TARGET [TARGET ...]  (targets: ${TARGETS[*]} all)"

: "${ACCOUNT:?Set ACCOUNT to your SLURM account}"
: "${PARTITION:?Set PARTITION to a GPU partition}"
: "${GRES:?Set GRES to the sbatch --gpus request of one job, e.g. a40:1 or 1}"
PROTEUS_PYTHON="${PROTEUS_PYTHON:-python}"
TIME_LIMIT="${TIME_LIMIT:-12:00:00}"
CPUS_PER_TASK="${CPUS_PER_TASK:-8}"
MEM="${MEM:-64G}"
DATASETS="${DATASETS:-BLCA-RA CRPC-Pluvicto CRPC-RA CRPC-UW CRPC-WCDT CUP HD-L PC-PDX PHA PHS SCLC SCLC-PDX}"
BAD_NODES_FILE=logs/slurm_bad_nodes.txt
mkdir -p logs

EXCLUDE=""
if [[ -s "${BAD_NODES_FILE}" ]]; then
    EXCLUDE=$(sed -e 's/#.*//' "${BAD_NODES_FILE}" | awk 'NF {print $1}' | paste -sd, -)
fi

released_model() {
    case "$1" in
        tds) echo manuscript_model ;;
        *) echo "manuscript_model_${1#tds-}" ;;
    esac
}

output_directory() {
    case "$1" in
        tds) echo BioDVN ;;
        tds-no-seq) echo BioDVN_NoSeq ;;
        tds-only-seq) echo BioDVN_OnlySeq ;;
        tds-scalars-only) echo BioDVN_ScalarsOnly ;;
        tds-signals-only) echo BioDVN_SignalsOnly ;;
        tds-signals-tss) echo BioDVN_SignalsTSS ;;
        tds-point) echo BioDVN_Point ;;
    esac
}

submit_target() {
    local target=$1 model directory dataset wrap="" job_id
    model=$(released_model "${target}")
    directory=$(output_directory "${target}")
    for dataset in ${DATASETS}; do
        wrap+="$(printf '%q ' env PYTHONUNBUFFERED=1 "${PROTEUS_PYTHON}" -m proteus predict \
            --model "${model}" --dataset "${dataset}" --out "results_holdout/${directory}/${dataset}")&& "
    done
    local options=(
        --parsable --job-name="predict_${model}" --output="logs/%x_%j.out" --error="logs/%x_%j.err"
        --account="${ACCOUNT}" --partition="${PARTITION}" --ntasks=1 --cpus-per-task="${CPUS_PER_TASK}"
        --mem="${MEM}" --gpus="${GRES}" --time="${TIME_LIMIT}"
    )
    if [[ -n "${EXCLUDE}" ]]; then
        options+=(--exclude="${EXCLUDE}")
    fi
    job_id=$(sbatch "${options[@]}" --wrap="${wrap}echo 'All datasets predicted.'")
    echo "Submitted predict_${model} -> results_holdout/${directory}/ as job ${job_id%%;*}"
}

if [[ $# -eq 0 ]]; then
    echo "${usage}" >&2
    exit 1
fi
requested_targets=()
for requested in "$@"; do
    if [[ "${requested}" == all ]]; then
        requested_targets+=("${TARGETS[@]}")
    elif [[ " ${TARGETS[*]} " == *" ${requested} "* ]]; then
        requested_targets+=("${requested}")
    else
        echo "Unknown target: ${requested}" >&2
        echo "${usage}" >&2
        exit 1
    fi
done
unreleased=()
for target in "${requested_targets[@]}"; do
    model=$(released_model "${target}")
    if [[ ! -f "trained_models/${model}.pt" || ! -f "trained_models/${model}.json" ]]; then
        unreleased+=("${model} (results_training/proteus_${target}-model/full_train/)")
    fi
done
if [[ ${#unreleased[@]} -gt 0 ]]; then
    echo "Not released in trained_models/ (weights .pt and architecture .json):" >&2
    printf '  %s\n' "${unreleased[@]}" >&2
    exit 1
fi
for target in "${requested_targets[@]}"; do
    submit_target "${target}"
done
