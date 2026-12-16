#!/usr/bin/env bash
# End-to-end smoke test of a tuning experiment before a long sweep.
#   1. CPU check on this node: the two search-space corners build, and a
#      forward/backward pass of the model and loss runs on random inputs.
#   2. Two coordinated trials of a scratch copy of the experiment (2 epochs of
#      50 steps, full validation so pooled metrics are defined) through the real
#      GPU-pool driver: SLURM submission, preloading, fold training, pooled tell
#      and the study report. Expect ~30-60 min, mostly sample preloading and
#      validation. Output: results_training/_smoke/.
#
#   ACCOUNT=<account> GPUS=<partition>/<gres>/<count> PROTEUS_PYTHON=<env>/bin/python scripts/slurm/tune_smoke.sh \
#       [configs/experiments/TDS_tuning/tds-v14_sweep.yaml]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

: "${ACCOUNT:?Set ACCOUNT to your SLURM account}"
: "${GPUS:?Set GPUS to PARTITION/GRES/COUNT[,...], e.g. gpu/a40:1/5}"
PROTEUS_PYTHON="${PROTEUS_PYTHON:-python}"
EXPERIMENT="${1:-configs/experiments/TDS_tuning/tds-v14_sweep.yaml}"
SMOKE_DIR=results_training/_smoke

echo "== 1/2 CPU model check for ${EXPERIMENT}"
"${PROTEUS_PYTHON}" - "${EXPERIMENT}" <<'EOF'
import sys

import torch

from proteus.data.store import REFERENCE_SCALARS, SCALAR_FEATURES
from proteus.model import BioDVN, BioDVNLoss
from proteus.model.mdn import Y_MAX
from proteus.training.experiment import load_experiment

experiment = load_experiment(sys.argv[1])
# The two corners of the search space: every parameter at its first choice
# (or lower bound), then at its last choice (or upper bound).
for end, bound in ((0, 'low'), (-1, 'high')):
    def pick(name, spec):
        return spec['choices'][end] if spec['type'] == 'categorical' else spec[bound]

    run = experiment.build(pick)
    model = BioDVN(run.model).train()
    loss_fn = BioDVNLoss(run.loss, sequence_only=run.model.sequence_only)
    batch = 64
    signals = torch.rand(batch, 2000, 9)
    signals[..., 8] = (torch.rand(batch, 2000) < 0.05).float()
    features = {
        'TSS_signals': signals,
        'TSS_nucleotides': torch.nn.functional.one_hot(torch.randint(0, 4, (batch, 2000)), 4).float(),
        'TSS_features': torch.randn(batch, len(SCALAR_FEATURES)), 'GB_features': torch.randn(batch, len(SCALAR_FEATURES)),
        'ref_scalars': torch.randn(batch, len(REFERENCE_SCALARS)),
    }
    tumor = torch.rand(batch, 1) * Y_MAX
    tumor[::4] = 0.0  # zero labels must also have finite CRPS gradients
    labels = {'tumor_exp': tumor, 'background_exp': torch.rand(batch, 1) * Y_MAX, 'TFX_label': torch.rand(batch, 1)}
    loss, metrics = loss_fn(model(features), labels)
    loss.backward()
    assert torch.isfinite(loss), metrics
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), f'Non-finite gradient: {name}'
    print(f'  {bound} corner: loss {float(loss):.4f} '
          + ' '.join(f'{key}={float(value):.3f}' for key, value in metrics.items()))
EOF

echo "== 2/2 Two coordinated trials through the GPU pool (scratch study under ${SMOKE_DIR})"
mkdir -p "${SMOKE_DIR}"
SMOKE_EXPERIMENT=$("${PROTEUS_PYTHON}" - "${EXPERIMENT}" "${SMOKE_DIR}" <<'EOF'
import sys
from pathlib import Path

import yaml

source, smoke_dir = Path(sys.argv[1]), Path(sys.argv[2])
document = yaml.safe_load(source.read_text())
document['name'] = f"{document['name']}_smoke"
document['output_dir'] = str(smoke_dir / document['name'])
document['tuning'].update({'n_trials': 2, 'n_startup_trials': 1})
document['training']['epochs'] = 2
document['data']['steps_per_epoch'] = 50
target = smoke_dir / f"{document['name']}.yaml"
target.write_text(yaml.safe_dump(document, sort_keys=False))
print(target)
EOF
)
rm -rf "${SMOKE_DIR}/$(basename "${SMOKE_EXPERIMENT}" .yaml)"

"${PROTEUS_PYTHON}" scripts/slurm/tune_pool.py \
    --experiment "${SMOKE_EXPERIMENT}" \
    --account "${ACCOUNT}" \
    --gpus "${GPUS}" \
    --mem "${MEM:-256G}" \
    --time 03:00:00 \
    --no-prune \
    --poll-seconds 30

echo "Smoke test finished. Inspect ${SMOKE_DIR}/*/report/ and ${SMOKE_DIR}/*/trial_*/CV-fold_*/plots/."
