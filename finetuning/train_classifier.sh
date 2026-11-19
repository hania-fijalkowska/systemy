#!/bin/bash
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=48gb
#SBATCH --time=0-04:00:00
#SBATCH --job-name=train_classifier
#SBATCH -p lem-gpu
#SBATCH --gres=gpu:hopper:1
#SBATCH --output=%x-%j.out

# Usage:  sbatch train_vit.sh                      (default settings)
#         sbatch train_vit.sh --epochs 20 --lr 1e-4 --output-dir runs/vit_lr1e-4
# Everything after the script name is passed on to train_classifier.py.
# If the job is stopped by the time limit, submit it again with the same --output-dir and add --resume.

IMAGE=/lustre/software-data/container-images/pytorch_latest.sif
export PYTHONUSERBASE=$HOME/pylibs
export HF_HOME=$HOME/hf_cache
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}

cd $HOME/birds
apptainer exec --nv $IMAGE python train_classifier.py \
      --splits splits.csv --image-root . --workers 8 "$@"