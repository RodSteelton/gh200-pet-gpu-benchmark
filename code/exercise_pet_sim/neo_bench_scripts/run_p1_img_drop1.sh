#!/bin/bash
#SBATCH -p gpu-gh200-public
#SBATCH --gres=gpu:1
#SBATCH -c 72
#SBATCH --mem=250G
#SBATCH -t 02:00:00
#SBATCH -J petP1_img_drop1
#SBATCH -o /sfs/ceph/hachi/standard/ivy-hip-monte/runP1_%j.out
# Paper 1. Run IMG: the original Rivanna event list (1e7 events, 200 ps) on the Grace CPU and the GH200, images saved.
# Run DROP1: control (scan 0, unchanged) and scans 0 to 9 with the earliest event removed, open ring, 200 ps.
R=/sfs/ceph/hachi/standard/ivy-hip-monte
export HOME=$R/home PATH=$R/envs/pet/bin:/usr/bin:/bin NUMBA_NUM_THREADS=72 XPET_WORKERS=30
cd $R/exercise_pet_sim/recon
date; hostname; nproc; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
md5sum bench_gpu.py projector_cuda.py fastmc_cuda.py dynamic_gpu.py dynamic_gpu.py.bak_20261128
# ---- IMG
DI=$R/recon_img; mkdir -p $DI
for f in events_fastmc_R280_slot_P90_10000000.npz sens_R280_slot_P90_v3.npy; do ln -sf $R/p1_inputs/$f $DI/$f; done
md5sum $DI/*.npz $DI/*.npy
echo "=== IMG $(date +%T)"
python bench_gpu.py --recon $DI --config R280_slot --body P90 --device both --ctrs 200 --repeats 1 --save-images || echo "FAILED IMG"
python -c "import json,glob;f=sorted(glob.glob('$DI/bench/bench_B_*.json'))[-1];d=json.load(open(f));print('n_emitted',d['inputs']['n_emitted'],'gpu',d['env'].get('gpu'),'agreement',d['ctr']['200'].get('agreement'))"
(cd $DI && tar czf $R/runP1img_files_$SLURM_JOB_ID.tgz bench)
# ---- DROP1
DF=$R/recon_F_seeds; A="--recon $DF --config R280_slot --state both --ctr 200"
echo "=== DROP1 control $(date +%T)"
python dynamic_gpu.py $A --real 0 --drop-first 0 --outdir dynamic_gpu_c200_ctl || echo "FAILED control"
for REAL in $(seq 0 9); do
  echo "=== DROP1 real $REAL $(date +%T)"
  python dynamic_gpu.py $A --real $REAL --drop-first 1 --outdir dynamic_gpu_c200_drop1 || echo "FAILED drop1 real $REAL"
  (cd $DF && tar czf $R/runP1drop1_json_$SLURM_JOB_ID.tgz dynamic_gpu_c200_ctl/*.json dynamic_gpu_c200_drop1/*.json)
done
date; echo "ALL DONE"
