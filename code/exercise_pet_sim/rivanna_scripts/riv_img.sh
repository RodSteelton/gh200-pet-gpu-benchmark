#!/bin/bash
#SBATCH -A berr_medical_imaging
#SBATCH -p gpu
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 00:30:00
#SBATCH -o /scratch/USER/neo_bench_rivanna/%x_%j.out
# Paper 1, run IMG: reconstruct the original Rivanna event list (1e7 events, 200 ps) on the CPU and the GPU and save the images.
# GPU type and job name (-J rivIMG_a100 / rivIMG_b200) come from the sbatch line.
module load cuda/12.8.0
R=/scratch/USER/neo_bench_rivanna
unset PYTHONPATH
export PATH=$R/env/bin:/usr/bin:/bin NUMBA_NUM_THREADS=16
TAG=$SLURM_JOB_NAME; DIR=$R/recon_img_${TAG#rivIMG_}; mkdir -p $DIR
for f in events_fastmc_R280_slot_P90_10000000.npz sens_R280_slot_P90_v3.npy; do ln -sf $R/p1_inputs/$f $DIR/$f; done
date; hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; nproc
md5sum $DIR/*.npz $DIR/*.npy
cd $R/exercise_pet_sim/recon; md5sum bench_gpu.py projector_cuda.py
echo "=== IMG $(date +%T)"
python bench_gpu.py --recon $DIR --config R280_slot --body P90 --device both --ctrs 200 --repeats 1 --save-images || echo "FAILED IMG"
python -c "import json,glob;f=sorted(glob.glob('$DIR/bench/bench_B_*.json'))[-1];d=json.load(open(f));print('n_emitted',d['inputs']['n_emitted'],'gpu',d['env'].get('gpu'),'agreement',d['ctr']['200'].get('agreement'))"
(cd $DIR && tar czf $R/${TAG}_files_$SLURM_JOB_ID.tgz bench)
date; echo "ALL DONE"
