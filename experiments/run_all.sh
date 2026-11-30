#!/usr/bin/env bash
# Reproduces every figure of the release from scratch.
#   bash experiments/run_all.sh           paper-scale settings
#   bash experiments/run_all.sh --quick   smoke test of all the scripts (minutes
#                                         on a CPU, the curves are meaningless);
#                                         it overwrites results/
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "${1:-}" == "--quick" ]]; then
  SNR=(--iters 10001);    SNR_FIG=(--checkpoint 10000)
  COV=(--iters 1);        COV_FIG=(--checkpoint 0)
  LIN=(--repeats 2);      TEACHER=(--epochs 1 --dry-run)
  STUDENT=(--epochs 1);   EVAL=(--epochs 1 --num-crops 1 2)
else
  SNR=(); SNR_FIG=(); COV=(); COV_FIG=(); LIN=(); TEACHER=(); STUDENT=(); EVAL=()
fi

# Figure 1
python experiments/train_snr.py --loss EMMSE ${SNR[@]+"${SNR[@]}"}
python experiments/train_snr.py --loss BCE ${SNR[@]+"${SNR[@]}"}
python experiments/figure1.py ${SNR_FIG[@]+"${SNR_FIG[@]}"}

# Figure 2
python experiments/train_sparse_covariance.py --loss EMMSE ${COV[@]+"${COV[@]}"}
python experiments/train_sparse_covariance.py --loss BCE ${COV[@]+"${COV[@]}"}
python experiments/figure2.py ${COV_FIG[@]+"${COV_FIG[@]}"}

# Figure 4
python experiments/train_cifar_teacher.py ${TEACHER[@]+"${TEACHER[@]}"}
python experiments/train_cifar_student.py --loss EMMSE ${STUDENT[@]+"${STUDENT[@]}"}
python experiments/train_cifar_student.py --loss BCE ${STUDENT[@]+"${STUDENT[@]}"}
python experiments/evaluate_cifar_student.py ${EVAL[@]+"${EVAL[@]}"}
python experiments/figure4.py

# Linear BCE as a regularizer
python experiments/linear_regularization.py ${LIN[@]+"${LIN[@]}"}
