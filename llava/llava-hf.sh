#!/bin/bash
#SBATCH --job-name=phoenix_translation_llava
#SBATCH --output=logs/out_%j.log
#SBATCH --error=logs/err_%j.log
#SBATCH --time=15:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --constraint="type_b"
#SBATCH --mail-user=daryumin@hse.ru
#SBATCH --partition=rocky

module purge
module load Python/PyTorch_GPU_v2.4

cd $SLURM_SUBMIT_DIR
mkdir -p logs

python llava_hf_train.py