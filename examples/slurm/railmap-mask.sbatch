#!/usr/bin/env bash
#SBATCH --job-name=railmap-mask
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH --output=railmap-mask-%j.out
set -o pipefail -o errexit -o nounset

CMD=${CMD:-"all_reduce_perf -b 8 -e 1G -f 2 -g 1"}

bind=$(railmap env --local-rank 0 --format slurm)
echo "railmap: $bind"
# shellcheck disable=SC2086
srun "$bind" --mpi=pmix railmap exec -- $CMD
