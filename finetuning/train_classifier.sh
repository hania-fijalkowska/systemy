#!/bin/bash
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=48gb
#SBATCH --time=0-04:00:00
#SBATCH --job-name=train_classifier
#SBATCH -p lem-gpu
#SBATCH --gres=gpu:hopper:1
#SBATCH --output=%x-%j.out

# Usage:  sbatch train_classifier.sh --run-name vit_b16
#         sbatch train_classifier.sh --model bioclip --run-name bioclip_lr1e-4 --lr 1e-4
#         sbatch train_classifier.sh --model bioclip2 --image-size 336 --batch-size 64 --run-name bioclip2_336_lr5e-6 --lr 5e-6
# Everything after the script name is passed on to train_classifier.py.
# Results go to runs/<family>/<run-name>, where <family> is vit, bioclip or bioclip2
# (chosen from --model). Without --model the default timm ViT is trained (family vit).
# If the job is stopped by the time limit, submit it again with the same --model and
# --run-name and add --resume. The same two arguments are used with --final-test.

IMAGE=/lustre/software-data/container-images/pytorch_latest.sif
export PYTHONUSERBASE=$HOME/pylibs
export HF_HOME=$HOME/hf_cache
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}

cd $HOME/birds
apptainer exec --nv $IMAGE python train_classifier.py \
      --splits splits.csv --image-root . --workers 8 "$@"
