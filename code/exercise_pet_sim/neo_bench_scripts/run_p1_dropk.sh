#!/bin/bash
#SBATCH -p gpu-gh200-public
#SBATCH --gres=gpu:1
#SBATCH -c 72
#SBATCH --mem=250G
#SBATCH -t 03:00:00
#SBATCH -J petP1_dropk
#SBATCH -o /sfs/ceph/hachi/standard/ivy-hip-monte/runP1k_%j.out
# Paper 1, run DROPK: GH200 scans of run FS repeated with events removed at random times (open ring, 200 ps).
# Part A: 4 random events removed, scans 0 to 19. Part B: unchanged control (scan 0), then 1 random event removed, scans 0 to 9.
# Usage: sbatch -J petP1k_A run_p1_dropk.sh A ; sbatch -J petP1k_B run_p1_dropk.sh B
PART=${1:-A}
R=/sfs/ceph/hachi/standard/ivy-hip-monte
export HOME=$R/home PATH=$R/envs/pet/bin:/usr/bin:/bin NUMBA_NUM_THREADS=72 XPET_WORKERS=30
cd $R/exercise_pet_sim/recon
date; hostname; nproc; echo "PART $PART"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
md5sum dynamic_gpu.py; echo "drop-random lines: $(grep -c drop-random dynamic_gpu.py)"
DF=$R/recon_F_seeds; A="--recon $DF --config R280_slot --state both --ctr 200"
T=$R/runP1dropk_${PART}_$SLURM_JOB_ID.tgz
if [ "$PART" = A ]; then
  for REAL in $(seq 0 19); do
    echo "=== DROP4 real $REAL $(date +%T)"
    python dynamic_gpu.py $A --real $REAL --drop-random 4 --outdir dynamic_gpu_c200_drop4 || echo "FAILED drop4 real $REAL"
    (cd $DF && tar czf $T dynamic_gpu_c200_drop4/*.json dynamic_gpu_c200_drop4/*.npz)
  done
else
  ORIG=$(cd $DF && ls dynamic_gpu_c200/gpu_R280_slot_*.npz 2>/dev/null)
  echo "original npz files: $(echo $ORIG | wc -w)"
  echo "=== control $(date +%T)"
  python dynamic_gpu.py $A --real 0 --drop-random 0 --outdir dynamic_gpu_c200_ctl2 || echo "FAILED control"
  for REAL in $(seq 0 9); do
    echo "=== DROPR1 real $REAL $(date +%T)"
    python dynamic_gpu.py $A --real $REAL --drop-random 1 --outdir dynamic_gpu_c200_dropr1 || echo "FAILED dropr1 real $REAL"
    (cd $DF && tar czf $T dynamic_gpu_c200_ctl2/*.json dynamic_gpu_c200_ctl2/*.npz dynamic_gpu_c200_dropr1/*.json dynamic_gpu_c200_dropr1/*.npz $ORIG)
  done
fi
date; echo "ALL DONE"
