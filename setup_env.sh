#!/bin/bash
# One-time setup on the cluster. Run it in an interactive job on a compute node,
# because apptainer is not available on the login node:
#   srun -p lem-gpu --gres=gpu:hopper:1 -c 8 --mem=48gb --time=0-01:00:00 --pty /bin/bash
#
# Installs the packages that the PyTorch container may lack into ~/pylibs and caches the
# pretrained weights (224 px and 384 px models) in ~/hf_cache.
IMAGE=/lustre/software-data/container-images/pytorch_latest.sif
export PYTHONUSERBASE=$HOME/pylibs
export HF_HOME=$HOME/hf_cache

apptainer exec $IMAGE pip install --user timm pandas pillow
apptainer exec $IMAGE python -c "import timm; timm.create_model('vit_base_patch16_224.augreg_in21k_ft_in1k', pretrained=True); print('weights 224 cached')"
apptainer exec $IMAGE python -c "import timm; timm.create_model('vit_base_patch16_384.augreg_in21k_ft_in1k', pretrained=True); print('weights 384 cached')"