#!/bin/bash
# One Satartia wind scenario on one Perlmutter GPU node (4 A100s): the Perlmutter version of
# ../run_scenario.sh.  Submit from the directory holding this script, the decks and the data files:
#
#   sbatch run_satartia.sbatch                         # 5 m/s from 270, heavy gas
#   SPEED=3 DIR=135 sbatch run_satartia.sbatch
#   INPUTS=inputs_satartia_dense197 TAG=dense197 sbatch run_satartia.sbatch
#   EXTRA="stop_time=120 erf.plot_per_1=30" sbatch run_satartia.sbatch
#
# Each run goes to scenarios/U<SPEED>_D<DIR>[_<TAG>]/.  400 x 400 x 56 cells in 16 boxes of
# 100 x 100 x 56: 4 boxes per GPU.
#SBATCH --account=<account>_g
#SBATCH --qos=regular
#SBATCH --constraint=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --gpu-bind=none
#SBATCH --time=02:00:00
#SBATCH --job-name=satartia
#SBATCH --output=satartia_%j.out
set -euo pipefail

SPEED=${SPEED:-5}; DIR=${DIR:-270}
INPUTS=${INPUTS:-inputs_satartia_heavygas}; TAG=${TAG:-heavygas}
HERE=${SLURM_SUBMIT_DIR:-$(pwd)}
EXE=$(ls "$HERE"/ERF3d*CUDA*.ex | head -1)
DECK="$HERE/$INPUTS"

# The modules the executable was built with (GNU Make builds load libcudart and the MPI GPU
# layer at run time from them), and python for make_sounding.py
source "${ERF_HOME:-$HERE/../../..}/Build/machines/perlmutter_erf.profile"
module load python

Z0=$(awk '$1=="erf.most.z0" {print $3}' "$DECK")
HREF=$(awk '$1=="inflow_log_law.height" {print $3}' "$DECK")
RUN="$HERE/scenarios/U${SPEED}_D${DIR}${TAG:+_$TAG}"
mkdir -p "$RUN"; cd "$RUN"
ln -sf "$HERE/terrain_erf.txt" "$HERE/terrain_erf_blend600.txt" "$HERE/release_rate.txt" .
python3 "$HERE/make_sounding.py" --speed "$SPEED" --height "$HREF" \
        --direction "$DIR" --z0 "$Z0" --out input_sounding

export MPICH_OFI_NIC_POLICY=GPU
export MPICH_GPU_SUPPORT_ENABLED=1
export SLURM_CPU_BIND=cores
srun -n 4 --cpus-per-task=32 --cpu-bind=cores bash -c "
  export CUDA_VISIBLE_DEVICES=\$((3-SLURM_LOCALID))
  $EXE $DECK inflow_log_law.speed=$SPEED inflow_log_law.direction=$DIR \
       amrex.use_gpu_aware_mpi=1 ${EXTRA:-}" 2>&1 | tee run.log
