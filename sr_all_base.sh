#!/bin/bash
#SBATCH --job-name=sr_all_base        # Job name
#SBATCH --output=sr_all_base.log  # Standard output log
#SBATCH --error=sr_all_base.log    # Standard error log
#SBATCH --ntasks=1               # Number of tasks (processes)
#SBATCH --cpus-per-task=12       # Number of CPU cores
#SBATCH --mem=64G               # Memory
#SBATCH --gres=gpu:1             # Number of GPUs
#SBATCH --partition=crtai2          # Partition/queue name

export CUDA_VISIBLE_DEVICES=2

python3 sr_all_base.py
