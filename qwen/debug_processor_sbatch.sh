#!/bin/bash
#SBATCH --job-name=phoenix_translation_qwen
#SBATCH --output=logs/out_%j.log
#SBATCH --error=logs/err_%j.log
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --constraint="type_d"
#SBATCH --mail-user=daryumin@hse.ru
#SBATCH --partition=rocky

module purge rocky
module load Python/PyTorch_GPU_v2.4

cd $SLURM_SUBMIT_DIR
mkdir -p logs

python debug_processor.py