#!/bin/bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -n kinematicrl python=3.9 -y
conda activate kinematicrl
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install -e .