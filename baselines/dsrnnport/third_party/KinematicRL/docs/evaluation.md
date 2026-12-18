# Evaluation

Evaluate a trained KinematicRL policy on held-out test scenarios.

## Prerequisites

A completed training run with checkpoints saved under a log directory (see [Training](training.md)). The evaluator reads the backed-up configs from the log directory, so no manual config copying is needed.

## Run Evaluation

Edit [`scripts/eval.sh`](../scripts/eval.sh) to set `LOG_DIR` to your experiment log path, then:

```bash
bash scripts/eval.sh
```

To visualize episodes, enable rendering:

```bash
# Edit scripts/eval.sh to include --render, or run directly:
python eval.py --log_dir logs/my_experiment --render
```

### What Happens

[`eval.py`](../eval.py) loads the training configs from `<log_dir>/backup/`, reconstructs the evaluation environment with the same wrappers used during training, and loads `best_model.zip` from `<log_dir>/models/`.

The evaluator ([`crowd_nav/evaluator/evaluator.py`](../crowd_nav/evaluator/evaluator.py)) runs episodes on the test set and reports metrics such as success rate and collision rate. Results are saved to `<log_dir>/results/`.

## Evaluation Settings

The number of test episodes is controlled by `Sim.test_size` in the backed-up `sim.yaml` (default: 500). Validation episodes (`Sim.val_size`, default: 100) are used during training for checkpoint selection.
