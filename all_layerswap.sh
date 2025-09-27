#!/bin/bash
#SBATCH --job-name=all_layerswap        # Job name
#SBATCH --output=all_layerswap.log  # Standard output log
#SBATCH --error=all_layerswap.log    # Standard error log
#SBATCH --ntasks=1               # Number of tasks (processes)
#SBATCH --cpus-per-task=12       # Number of CPU cores
#SBATCH --mem=64G               # Memory
#SBATCH --partition=crtai2          # Partition/queue name

python3 all_layerswap.py
