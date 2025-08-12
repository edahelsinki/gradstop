#!/bin/bash
#SBATCH --job-name=grad24_transfer_learning
#SBATCH -o experiments/logs/%A_%a_transfer.log
#SBATCH -p short
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=1-10

module load Python/3.10.4-GCCcore-11.3.0
source venv/bin/activate
python transfer_learning.py $SLURM_ARRAY_TASK_ID
