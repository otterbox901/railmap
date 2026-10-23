#!/usr/bin/env bash
#SBATCH --job-name=railmap
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH --output=railmap-%j.out
set -o pipefail -o errexit -o nounset

CMD=${CMD:-"all_reduce_perf -b 8 -e 1G -f 2 -g 1"}

srun --nodes="$SLURM_JOB_NUM_NODES" --ntasks="$SLURM_JOB_NUM_NODES" --ntasks-per-node=1 railmap doctor

# shellcheck disable=SC2086
srun --cpu-bind=none --mpi=pmix railmap exec -- $CMD
