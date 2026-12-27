#!/bin/bash
#SBATCH -p gpu-gh200-public
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 01:30:00
#SBATCH -J petP1_fs16
#SBATCH -o /sfs/ceph/hachi/standard/ivy-hip-monte/runP1fs16_%j.out
# Paper 1, run FS16: 8 scans of run FS on the GH200 with 16 CPU cores, as allocated on Rivanna GPU jobs.
# Both rings, 200 ps, scans 0 and 1, rest and stress. Cached sensitivity images copied so none is made during timing.
R=/sfs/ceph/hachi/standard/ivy-hip-monte
export HOME=$R/home PATH=$R/envs/pet/bin:/usr/bin:/bin NUMBA_NUM_THREADS=16
cd $R/exercise_pet_sim/recon
date; hostname; nproc; taskset -cp $$; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
md5sum dynamic_gpu.py
DF=$R/recon_F_16c; mkdir -p $DF
cp -n $R/recon_F_seeds/sens_*.npy $DF/; ls -l $DF
for REAL in 0 1; do
  for CFG in R280_slot R350_closed; do
    echo "=== real $REAL $CFG 200 ps $(date +%T)"
    python dynamic_gpu.py --recon $DF --config $CFG --state both --real $REAL --ctr 200 --outdir dynamic_gpu_c200_16c || echo "FAILED real $REAL $CFG"
  done
  (cd $DF && tar czf $R/runP1fs16_json_$SLURM_JOB_ID.tgz dynamic_gpu_c200_16c/*.json)
done
date; echo "ALL DONE"
