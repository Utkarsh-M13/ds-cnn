#!/bin/bash
#SBATCH --job-name=kws_acc_k5_r4
#SBATCH --account=cis260440-ai
#SBATCH --partition=ai
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --array=0-3
#SBATCH --output=acc_k5_r4_%A_%a.log

# Round 4 of the K5 accuracy experiments (13 MFCC x 49 frames, width 64, depth 4,
# 120 ms NN on the nRF5340). All tasks use the round 3 pick recipe:
# cosine 400 epochs + background noise (k5n400, 90.82% post-QAT, config seed).
#
#   task 0  acc_k5_n400_s2     : the pick, train seed 2  } run-to-run spread of the pick,
#   task 1  acc_k5_n400_s3     : the pick, train seed 3  } so later deltas can be judged
#   task 2  acc_k5_n400_sr8k   : the pick at 8 kHz (config seed): clean A/B vs the pick.
#                                v1 data gave +2.7 pts at the same NN cost (Bisti's sr8k run).
#   task 3  acc_k5_n400_sr8k_s2: task 2, train seed 2.
#
# 8 kHz keeps the input at 13 x 49, so the NN graph and its 120 ms do not change.
# The board would capture at 16 kHz and drop every other sample (as on Yarek's sr8k branch).
#
# Wall time: round 3 task 0 (same recipe) needed about 7 min. Limit 15 min.
#
# ---- Login-node smoke test: run this first, every time, before sbatch ----
#   for t in 0 1 2 3; do SMOKE=1 SLURM_ARRAY_TASK_ID=$t SLURM_SUBMIT_DIR=$PWD bash anvil_acc_k5_r4_v2.sbatch > smoke_r4_$t.log 2>&1 && echo "$t OK" || echo "$t FAILED (see smoke_r4_$t.log)"; done
# It runs all three steps of each task on a tiny subset:
#   1) float training (--smoke: 2,000 clips, 1 epoch). This also builds any new MFCC
#      cache on the full dataset (the 8 kHz noise cache for task 2), so the GPU job skips it.
#      Only one task may build a cache (np.savez is not atomic): task 2 builds it, task 3 reuses it.
#   2) export_weights.py under Keras 3, on a copy of the round 3 float pick.
#   3) QAT under Keras 2 (--smoke), initialised from that copy, on this task's cache.
# The plain --smoke float run returns before it saves a checkpoint, so steps 2 and 3
# use the existing pick checkpoint (same 13 x 49 input). That checks the env, the
# Keras 2 / tfmot path and the task's QAT cache, which a float-only smoke cannot.
#
# Submit (only after every smoke task prints OK):
#   sbatch anvil_acc_k5_r4_v2.sbatch
# Fallback queue:
#   sbatch -A cis260440-gpu -p gpu anvil_acc_k5_r4_v2.sbatch
# Results:
#   grep -HE "float accuracy|post-QAT accuracy" acc_k5_r4_*.log
#   sacct -j <jobid> --format=JobID,State,Elapsed,Timelimit

set -euo pipefail

module load modtree/gpu
module load anaconda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$HOME/qatenv"

cd "$SLURM_SUBMIT_DIR"

NOISE_DIR="${NOISE_DIR:-downloads/speech_commands_v0.02/_background_noise_}"
PICK="${PICK:-runs/acc_k5_cos400_noise/kws_tf.keras}"   # round 3 float pick (smoke only)
BASE=(--num-mfcc 13 --frame-stride-ms 20)
FEAT=(--noise-aug --noise-copies 1 --snr-min 0 --snr-max 15 --noise-dir "$NOISE_DIR")
RECIPE=(--epochs 400 --lr-schedule cosine --warmup-epochs 5)
SEED=()

case "${SLURM_ARRAY_TASK_ID:-0}" in
  0) RUN=acc_k5_n400_s2;      SEED=(--train-seed 2) ;;
  1) RUN=acc_k5_n400_s3;      SEED=(--train-seed 3) ;;
  2) RUN=acc_k5_n400_sr8k;    BASE+=(--sample-rate 8000) ;;
  3) RUN=acc_k5_n400_sr8k_s2; BASE+=(--sample-rate 8000); SEED=(--train-seed 2) ;;
  *) echo "unknown array task ${SLURM_ARRAY_TASK_ID}"; exit 1 ;;
esac
echo "[job] task=${SLURM_ARRAY_TASK_ID:-0} run=$RUN feat=${BASE[*]} ${FEAT[*]} recipe=${RECIPE[*]} ${SEED[*]:-}"

if ! ls "$NOISE_DIR"/*.wav >/dev/null 2>&1; then
  echo "[error] no background-noise wavs in $NOISE_DIR."
  echo "        Set NOISE_DIR=/path/to/_background_noise_ (sbatch --export=ALL,NOISE_DIR=...)."
  exit 1
fi

if [[ "${SMOKE:-0}" == "1" ]]; then
  if [[ ! -e "$PICK" ]]; then
    echo "[error] smoke needs the round 3 float pick at $PICK (set PICK=...)."
    exit 1
  fi
  SM="runs/_smoke_r4_${SLURM_ARRAY_TASK_ID:-0}"
  rm -rf "$SM" && mkdir -p "$SM"
  cp -r "$PICK" "$SM/kws_tf.keras"
  [[ -f "${PICK%.keras}.json" ]] && cp "${PICK%.keras}.json" "$SM/kws_tf.json"

  echo "[smoke] 1/3 float training"
  env -u TF_USE_LEGACY_KERAS python src/train_tf.py \
    --arch dscnn --width 64 --depth 4 "${BASE[@]}" "${FEAT[@]}" "${RECIPE[@]}" \
    ${SEED[@]+"${SEED[@]}"} --mixup 0.2 --label-smoothing 0.05 --smoke --run-name "${RUN}_smoke"

  echo "[smoke] 2/3 export_weights (Keras 3)"
  env -u TF_USE_LEGACY_KERAS python tools/export_weights.py "$SM/kws_tf.keras"

  echo "[smoke] 3/3 QAT (Keras 2)"
  TF_USE_LEGACY_KERAS=1 python src/train_tf.py --init "$SM/kws_tf.keras" --epochs 0 \
    "${BASE[@]}" "${FEAT[@]}" --qat --smoke --run-name "${RUN}_qat_smoke"

  rm -rf "$SM"
  echo "[smoke] all 3 steps OK for $RUN"
  exit 0
fi

# 1) Float training under Keras 3.
env -u TF_USE_LEGACY_KERAS python src/train_tf.py \
  --arch dscnn --width 64 --depth 4 "${BASE[@]}" "${FEAT[@]}" "${RECIPE[@]}" \
  ${SEED[@]+"${SEED[@]}"} --mixup 0.2 --label-smoothing 0.05 \
  --run-name "$RUN"

# 2) QAT under Keras 2, from a version-agnostic weights bundle.
env -u TF_USE_LEGACY_KERAS python tools/export_weights.py "runs/$RUN/kws_tf.keras"
export TF_USE_LEGACY_KERAS=1
python src/train_tf.py --init "runs/$RUN/kws_tf.keras" --epochs 0 \
  "${BASE[@]}" "${FEAT[@]}" --qat --run-name "${RUN}_qat"
