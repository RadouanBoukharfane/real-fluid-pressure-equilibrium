#!/bin/bash
# One node, all cores. The arguments are passed to "reproduce.py run". Examples (from the root of the repository):
#   sbatch [-p PARTITION -A ACCOUNT] slurm/job.slurm --tier standard
#   sbatch [-p PARTITION -A ACCOUNT] slurm/job.slurm --task 'jet/40_HLLC'
# Several jobs can run at the same time if they do not share tasks. Load the compiler and Python in slurm/env.sh if needed.
#SBATCH --job-name=pec
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --output=slurm_%j.log
cd "$SLURM_SUBMIT_DIR" || exit 1
if [ -f slurm/env.sh ]; then source slurm/env.sh; fi
unset OMP_PLACES OMP_PROC_BIND
numa=""; if command -v numactl > /dev/null; then numa="numactl --interleave=all"; fi
$numa python3 reproduce.py run "$@"
