#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export DATA_ROOT="${DATA_ROOT:-/root/workspace/Endo-2DTAM/data/C3VD}"
export RESULTS_ROOT="${RESULTS_ROOT:-/root/workspace/endo/EndoGmap/experiments/endogmap_c3vd_feature_guardedre}"

python -u scripts/eval_supplementary.py \
    --data-root "${DATA_ROOT}" \
    --results-root "${RESULTS_ROOT}" \
    --sequences cecum_t1_b cecum_t2_b cecum_t3_a \
                sigmoid_t1_a sigmoid_t2_a sigmoid_t3_a \
                trans_t1_b trans_t2_c trans_t4_a trans_t4_b \
    --motion-split train --rgb-split test --gaps 1 5 10 "$@"
