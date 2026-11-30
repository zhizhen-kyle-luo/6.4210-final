#!/bin/bash
# One residual PPO run per array task (task id = seed), then its held-out evaluation at rot 0 and 1.
#     sbatch --array=0,2 [-p <partition>] [--time=...] cluster/residual.sbatch
# Defaults train the raw-input clean residual: STATS is an identity norm_stats file, so obs are only clipped.
# NAME, STATS and FLAGS select another condition, e.g.
#     NAME=res_noise STATS=data/dp_training/norm_stats.json FLAGS="--hole-offset-range 0 0.006 --hole-rot-range-deg 0 1"
# Resubmitting the same command resumes each run from its newest checkpoint.
#SBATCH --job-name=peg-res
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
source cluster/env.sh
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

SEED=$SLURM_ARRAY_TASK_ID
RUN=${NAME:-res_clean_raw}_s$SEED
STATS=${STATS:-data/identity_norm_stats.json}
BASE=${BASE:-base_ckpts/dp_clean_s1_final.pt}
if [ "$STATS" = data/identity_norm_stats.json ] && [ ! -f "$STATS" ]; then
    mkdir -p data
    python -c "import json; json.dump({'norm_stats': {'state': {'mean': [0.0] * 43, 'std': [1.0] * 43}}}, open('$STATS', 'w'))"
fi

if [ ! -f runs/$RUN/final_ckpt.pt ]; then
    CKPT=$(ls -t runs/$RUN/ckpt_*.pt 2>/dev/null | head -1 || true)
    # ppo.py's resume needs every original flag again
    python ppo.py --base-checkpoint $BASE --obs-norm-stats $STATS --starts start_states/train/states.pt \
        --seed $SEED --exp-name $RUN --no-capture-video ${FLAGS:-} ${CKPT:+--checkpoint $CKPT}
fi

mkdir -p results/residual_heldout
for r in 0 1; do
    python evaluate.py --policy dp_policy:make_residual --policy-kwargs "{\"checkpoint\": \"runs/$RUN/final_ckpt.pt\"}" \
        --starts start_states/eval/states.pt --noise-mm 0 2 4 6 --rot-deg $r --seed 0 --sim-backend physx_cuda \
        --num-envs 100 --log-steps --out results/residual_heldout/${RUN}_final_ckpt_rot$r.json
done
echo "residual run $RUN finished"
