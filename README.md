# gh200-pet-gpu-benchmark

Benchmark codes and result tables for a study of a GPU (CUDA) port of a fast Monte Carlo and time-of-flight (TOF) list-mode OSEM reconstruction for PET. The work compares an NVIDIA GH200 (UVA NEO cluster) with an Afton CPU node, an A100 and a B200 on UVA's Rivanna cluster, using an open-ring exercise cardiac PET scanner model as the workload.

Paper: in preparation (Physics in Medicine and Biology). Citation and DOI will be added when available.

## Layout

- `code/exercise_pet_sim/`  scanner model, phantoms, simulation, reconstruction and the CUDA ports.
  - `recon/projector_cuda.py`, `recon/fastmc_cuda.py`  CUDA versions of the projector and fast Monte Carlo (numba-cuda).
  - `recon/bench_gpu.py`, `recon/bench_mc.py`, `recon/dynamic_gpu.py`  benchmarks (TOF OSEM, Monte Carlo, 15O-water dynamic scans).
  - `neo_bench_scripts/`  Slurm scripts and `collect_FS.py` for the benchmark runs, including the 120 scan run (run FS) and runs IMG, DROP1, FS16 and DROP (`run_p1_img_drop1.sh`, `run_p1_fs16.sh`, `run_p1_dropk.sh`).
  - `rivanna_scripts/`  Slurm scripts for run IMG on the Rivanna A100 and B200 nodes (`riv_img.sh`, `p1_inputs.sh`).
  - `README_neo_bench.md`  build notes and self tests (written 2026-11-10).
  - `data/`  P50 and P90 body phantoms.
- `results/`  benchmark JSON files, Slurm logs, GPU utilization CSVs, and the summaries for each run (`CDE`, `FS`, `FS_a100`, `FS_b200`, `rivanna`). Reconstructed image arrays (`*.npy`) and archives of per-scan files (`*.tgz`) are not included because of size.
- `tables/`  the paper's tables as CSV and Markdown.
- `paper_scripts/`  scripts that build the paper's figures and tables from the results; `paper_scripts/draft7/` holds the fidelity analysis (`fidelity_analysis.py`), the analysis of runs IMG, DROP1 and FS16 (`p1_analysis.py`, `make_p1.py`) and the numbers check (`qc_numbers.py`); `paper_scripts/draft8/` holds the analysis of run DROP (`dropk_analysis.py`, `dropk_frames.py`).
- `results/p1/`  Slurm logs and per-scan archives of runs IMG, DROP1, FS16 and DROP (`neo/`, `rivanna/`). The two `runP1dropk_*.tgz` archives hold the JSON and frame-level npz files of run DROP and of the original open-ring scans of run FS.

## Running

Self tests on a GPU node, with a numba-cuda environment active:

    cd code/exercise_pet_sim/recon
    python bench_gpu.py --selftest
    python bench_mc.py --selftest

Benchmarks write JSON files to `DIR/bench/`:

    python bench_mc.py  --recon DIR --config R280_slot --body P90
    python bench_gpu.py --recon DIR --config R350_closed --body P90 --save-images

## Notes

- Slurm scripts use UVA cluster paths, module names and account settings; edit them for another system.
- Simulated event files are large and are not included. They are available from the corresponding author upon reasonable request.
- AI use: a generative AI assistant (Claude, Anthropic) helped write the CUDA ports and analysis scripts under the direction of the authors. The GPU codes were checked against the CPU codes. See the paper for details.

## Changes

- v1.1.0: supplementary table S5 now lists task times only and table S6 lists the differences of run E from the old results (`paper_scripts/make_tables_S5_S6.py`; the v1.0.0 script is kept as `make_tables_S5_S6_v1.0.0.py`). Note: the physical outputs of `recon/countrate.py` and of the motion variants rest on models that were revised later and are not results; count rates and exercise motion of the scanner are treated in the companion paper.
- v1.1.0 (2026-11-28): `dynamic_gpu.py` gains `--drop-first N`, which removes the N earliest simulated events before reconstruction (run DROP1; the default 0 leaves results unchanged). Added the scripts, logs and tables for runs IMG (identical event list reconstructed on every system), DROP1 and FS16 (GH200 limited to 16 CPU cores), and the fidelity tables (`tables/fs_paired.csv`, `fs_trues.csv`, `gpu_vs_cpu.csv`, `img_agreement.csv`, `drop1.csv`, `fs16.csv`). `dynamic_gpu.py` also gains `--drop-random N` (with `--drop-seed`), which removes N events chosen at random before reconstruction (run DROP, added 2026-11-29; the default 0 leaves results unchanged), and now writes the per-segment MBF values and frame counts into each result file. Added the script, logs, results and table for run DROP (`run_p1_dropk.sh`, `results/p1/neo/runP1k_*.out`, `runP1dropk_*.tgz`, `tables/dropk.csv`).
- v1.0.0: initial release.

## License

MIT License, copyright (c) 2026 Stuart S. Berr. See `LICENSE`.
