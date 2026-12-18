# Installation

## Setup

### Automated Project Dependency Installation

From the repository root:

```bash
bash setup.sh
```

This creates a Conda environment named `kinematicrl`, installs PyTorch with CUDA 12.1 support, and installs the remaining dependencies (see [`requirements.txt`](../requirements.txt) for the full list).

### Install Python-RVO2

Human agents use the ORCA policy, which requires the [RVO2 library](https://github.com/sybrenstuvel/Python-RVO2). Activate the newly created `kinematicrl` Conda environment and install Python-RVO2 following the upstream repository instructions. On Ubuntu 20.04, the installation commands are:

```bash
git clone https://github.com/sybrenstuvel/Python-RVO2.git
cd Python-RVO2
python setup.py build
python setup.py install
```
