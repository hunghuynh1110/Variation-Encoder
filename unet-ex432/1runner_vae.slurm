#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:p100:1
#SBATCH --partition=p100
#SBATCH --time=0-02:00:00
#SBATCH --job-name=unet_432
#SBATCH --output=logs/%j.out

source ~/miniconda3/bin/activate
conda activate torch

mkdir -p logs figs ckpts
python train_unet.py
