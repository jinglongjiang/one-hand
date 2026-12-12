# Custom Development

KinematicRL is organized into modular components. This guide explains how to extend each part of the codebase.

## Configuration-Driven Workflow

Most experiments require only YAML changes — no code modifications:

1. [`configs/sim_benchmark.yaml`](../configs/sim_benchmark.yaml) or [`configs/sim_realworld.yaml`](../configs/sim_realworld.yaml) — environment, rewards, sensor, human/robot parameters
2. [`configs/robot_ilqr_benchmark.yaml`](../configs/robot_ilqr_benchmark.yaml) or a custom robot/iLQR YAML — robot control bounds and iLQR cost weights (passed via `--robot_ilqr_config`)
3. [`configs/train_benchmark.yaml`](../configs/train_benchmark.yaml) or [`configs/train_realworld.yaml`](../configs/train_realworld.yaml) — training hyperparameters
4. [`configs/policy.yaml`](../configs/policy.yaml) — iLQR solver and network architecture

### Adapting to a New Robot Configuration

When changing robot configurations (faster/slower robots), we recommend tuning two things:

1. **Reward scales** (in the simulation YAML) — slower robots or harder scenarios tend to produce longer episodes, so reward magnitudes may need rescaling. For example, the benchmark setting uses `success_reward: 1.0` in [`configs/sim_benchmark.yaml`](../configs/sim_benchmark.yaml), while the real-world setting uses `success_reward: 3.5` in [`configs/sim_realworld.yaml`](../configs/sim_realworld.yaml) to account for longer navigation times.
2. **PPO learning rate** (in the training YAML) — adjust `rl.rl_learning_rate` as needed. The shipped configs use `0.0002` for benchmark ([`configs/train_benchmark.yaml`](../configs/train_benchmark.yaml)) and `0.0003` for real-world deployment ([`configs/train_realworld.yaml`](../configs/train_realworld.yaml)).

Other training hyperparameters (imitation episode counts, batch sizes, network architecture) have worked well across both settings without modification.

## Extending the Simulation (`crowd_sim/`)

| Subdirectory | Purpose |
|--------------|---------|
| [`agent/`](crowd_sim/agent/) | Robot and human agent definitions |
| [`models/`](crowd_sim/models/) | Robot kinematic models; add new robot types by subclassing `BaseModel` and `BaseConfig` |
| [`common/sensors/`](crowd_sim/common/sensors/) | Observation sensors (LiDAR, coordinate LiDAR) |
| [`policy/`](crowd_sim/policy/) | Human navigation policies (ORCA) |
| [`wrappers/`](crowd_sim/wrappers/) | Gymnasium wrappers for action normalization, domain randomization, observation history |

To add a new robot platform, create a new folder under `crowd_sim/models/` with a config class and dynamics model, then reference it from the environment setup in [`crowd_sim/crowd_sim.py`](../crowd_sim/crowd_sim.py).

## Extending the iLQR Controller (`crowd_nav/algorithms/ilqr/`)

| File | Purpose |
|------|---------|
| [`nav_ilqr.py`](../crowd_nav/algorithms/ilqr/nav_ilqr.py) | Vectorized iLQR solver (`NaviLQR`) |
| [`costs/differential_drive_nav_cost.py`](../crowd_nav/algorithms/ilqr/costs/differential_drive_nav_cost.py) | Navigation cost: goal, control, and human avoidance terms |
| [`costs/base_cost.py`](../crowd_nav/algorithms/ilqr/costs/base_cost.py) | Base cost interface |

To modify the expert behavior, edit the iLQR weights in your robot/iLQR YAML (e.g. [`configs/robot_ilqr_benchmark.yaml`](../configs/robot_ilqr_benchmark.yaml)) or add new cost terms by extending the cost classes in [`costs/differential_drive_nav_cost.py`](../crowd_nav/algorithms/ilqr/costs/differential_drive_nav_cost.py). The solver (`NaviLQR`) handles batched inputs via `n_envs` and integrates with vectorized Gymnasium environments.

For automated weight search, see [`crowd_nav/helper/optuna/`](../crowd_nav/helper/optuna/) and [`ilqr_param_search.py`](../ilqr_param_search.py).

## Extending the Policy Network (`crowd_nav/algorithms/kinematicrl/`)

| File | Purpose |
|------|---------|
| [`kinematicRL.py`](../crowd_nav/algorithms/kinematicrl/kinematicRL.py) | PPO training wrapper |
| [`gated_transformer.py`](../crowd_nav/algorithms/kinematicrl/gated_transformer.py) | Default KinematicRL policy (gated transformer) |

Reusable building blocks live in [`crowd_nav/modules/`](../crowd_nav/modules/):

- `unbiased_residual_gating_block.py` — gating mechanism
- `mlp_ac.py` — MLP actor-critic layers
- `pe.py` — positional encoding

To use a custom policy architecture, implement a Stable-Baselines3-compatible policy class and register it in `KinematicRL.setup_training()`.

## Extending the Training Pipeline (`crowd_nav/trainer/`)

| File | Purpose |
|------|---------|
| [`trainer.py`](../crowd_nav/trainer/trainer.py) | End-to-end training orchestration |
| [`imitation.py`](../crowd_nav/trainer/imitation.py) | Expert data collection, behavior cloning, and DAgger |

Key extension points:

- **Change the expert** — swap `NaviLQR` for another controller in `Trainer.__init__`.
- **Change the IL algorithm** — modify `Imitation.learn_from_control()` or `Imitation.DAgger()`.
- **Change the RL algorithm** — replace PPO in `KinematicRL.setup_training()` with another Stable-Baselines3 algorithm.

## Adding Environment Wrappers

Wrappers are factory functions in [`crowd_sim/wrappers/`](../crowd_sim/wrappers/). To add a new wrapper:

1. Implement the wrapper class following the Gymnasium wrapper API.
2. Add a factory function (e.g., `myWrapper_fn()`) in the appropriate file.
3. Register it in `Trainer.__init__` or `eval.py`'s `get_wrappers()`. Be mindful of wrapper order.

## Project Entry Points

| Script | Role |
|--------|------|
| [`train.py`](../train.py) | Main training entry point |
| [`eval.py`](../eval.py) | Evaluation entry point |
| [`ilqr_param_search.py`](../ilqr_param_search.py) | iLQR weight hyperparameter search |
