#!/usr/bin/env bash
# Parallel hyperparameter search for the XGBoost comparator: WORKERS single-GPU
# SLURM jobs run analysis.XGBoost.tune on one shared study, each with its own
# sampler seed. Run from an environment whose python has a CUDA build of
# XGBoost. Each job stops starting trials after HOURS; a trial in
# progress then finishes, so TIME_LIMIT leaves room for it. Rerun to add workers.
#
#   ACCOUNT=<account> PARTITION=<partition> GRES=<gres> ./analysis/XGBoost/tune_parallel.sh full
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

FEATURES="${1:?usage: tune_parallel.sh scalars|full}"
WORKERS="${WORKERS:-16}"
HOURS="${HOURS:-10}"
TIME_LIMIT="${TIME_LIMIT:-14:00:00}"
: "${ACCOUNT:?Set ACCOUNT to your SLURM account}"
: "${PARTITION:?Set PARTITION to a GPU partition}"
: "${GRES:?Set GRES to the sbatch --gpus request of one job, e.g. a40:1 or 1}"
XGB_PYTHON="${XGB_PYTHON:-$(command -v python)}"
# Offsets worker numbers so a second submission does not repeat the first one's seeds.
FIRST_WORKER="${FIRST_WORKER:-1}"
mkdir -p logs "results_training/tuning_runs/xgboost_${FEATURES}"

# The jobs run this interpreter, so fail here rather than in every worker if it is the wrong environment.
if ! "${XGB_PYTHON}" -c "import xgboost, sys; sys.exit(0 if xgboost.build_info()['USE_CUDA'] else 1)"; then
    echo "${XGB_PYTHON} has no CUDA build of XGBoost; activate an environment that has one or set XGB_PYTHON to its python." >&2
    exit 1
fi

for ((worker = FIRST_WORKER; worker < FIRST_WORKER + WORKERS; worker++)); do
    job_id=$(sbatch --parsable --job-name="xgboost_${FEATURES}_w${worker}" --output="logs/%x_%j.out" --error="logs/%x_%j.err" \
        --account="${ACCOUNT}" --partition="${PARTITION}" --ntasks=1 --cpus-per-task="${CPUS_PER_TASK:-8}" \
        --mem="${MEM:-64G}" --gpus="${GRES}" --time="${TIME_LIMIT}" \
        --wrap="env PYTHONUNBUFFERED=1 $(printf '%q ' "${XGB_PYTHON}" -m analysis.XGBoost.tune --features "${FEATURES}" --hours "${HOURS}" --worker "${worker}")")
    echo "Submitted worker ${worker} as job ${job_id%%;*}"
done
