# Training

Training follows a three-step pipeline: choose a configuration, optionally tune iLQR cost weights, then run the full imitation + RL training loop.

## 1. Choose a Configuration

This repository provides two preset simulation configurations:

| Goal | Train script | Simulation YAML | Robot/iLQR YAML | Training YAML | Robot / sensor |
|------|--------------|-----------------|-----------------|---------------|----------------|
| Reproduce thesis benchmark results | `scripts/train_benchmark.sh` | [`configs/sim_benchmark.yaml`](../configs/sim_benchmark.yaml) | [`configs/robot_ilqr_benchmark.yaml`](../configs/robot_ilqr_benchmark.yaml) | [`configs/train_benchmark.yaml`](../configs/train_benchmark.yaml) | Fast TurtleBot-like robot, unlimited LiDAR (`scan_range=20`) |
| Train for real-world deployment | `scripts/train_realworld.sh` | [`configs/sim_realworld.yaml`](../configs/sim_realworld.yaml) | [`configs/robot_ilqr_realworld.yaml`](../configs/robot_ilqr_realworld.yaml) | [`configs/train_realworld.yaml`](../configs/train_realworld.yaml) | Slower real-robot limits, limited LiDAR (`scan_range=6`) |

Robot dynamics bounds and iLQR cost weights are defined in standalone YAML files such as [`configs/robot_ilqr_benchmark.yaml`](../configs/robot_ilqr_benchmark.yaml). Pass the file path explicitly via `--robot_ilqr_config`:

```bash
bash scripts/train_benchmark.sh
bash scripts/train_realworld.sh
```

### Custom robot/iLQR config

Create a new YAML that follows the same structure:

```yaml
control_upper_bound: [[v_max, w_max], [a_max, alpha_max]]
control_lower_bound: [[v_min, w_min], [a_min, alpha_min]]
ilqr:
  first_order_goal_weights: [...]
  second_order_goal_weights: [...]
  first_order_control_weights: [...]
  second_order_control_weights: [...]
  human_weight: ...
```

Then pass it to training:

```bash
python train.py \
    --logs_dir logs/my_robot \
    --env_config configs/sim_realworld.yaml \
    --train_config configs/train_realworld.yaml \
    --policy_config configs/policy.yaml \
    --robot_ilqr_config configs/my_robot_ilqr.yaml
```

Other training settings live in:

| File | What to configure |
|------|-------------------|
| [`configs/train_benchmark.yaml`](../configs/train_benchmark.yaml) or [`configs/train_realworld.yaml`](../configs/train_realworld.yaml) | Number of parallel envs, imitation/RL episode counts, learning rates, controller order |
| [`configs/policy.yaml`](../configs/policy.yaml) | iLQR solver settings and KinematicRL network architecture |

The `order` field under `Robot` in the simulation YAML (1 or 2) selects first-order (velocity) or second-order (acceleration) differential-drive dynamics and determines the action space accordingly.

## 2. Tune iLQR Cost Weights (Optional)

If you change robot control bounds or simulation settings, search for cost weights that yield a reliable iLQR expert before training.

```bash
bash scripts/ilqr_param_search.sh
```

This runs a 100-trial Optuna study maximizing second-order iLQR success rate. Results are logged to `ilqr_weight_search.log`.


### Applying search results

When the search completes, copy the best weights from the log into the `ilqr` block of your robot/iLQR YAML. For example, the tail of a second-order search log looks like:

```
--- Tuning Completed ---
Best Success Rate: 0.6
Best Weights:
  goal_xy: 10.025613241397146
  goal_theta: 22.00689097948614
  goal_v: 5.593272131614409
  goal_w: 0.8060739403365298
  control_v: 12.968965437957081
  control_w: 13.066816614177514
  human_weight: 7.856930816584266
Suggested robot_ilqr config entry (second-order):
  second_order_goal_weights: [10.025613241397146, 10.025613241397146, 22.00689097948614, 5.593272131614409, 0.8060739403365298]
  second_order_control_weights: [12.968965437957081, 13.066816614177514]
  human_weight: 7.856930816584266
```

Update the file you pass to `--robot_ilqr_config`:

```yaml
ilqr:
  second_order_goal_weights: [10.026, 10.026, 22.007, 5.593, 0.806]
  second_order_control_weights: [12.969, 13.067]
  human_weight: 7.857
```

## 3. Run Training

```bash
bash scripts/train_benchmark.sh
bash scripts/train_realworld.sh
```

Edit the scripts to point to your desired log directory if needed. Each run saves `backup/robot_ilqr.yaml` so evaluation can reload the same robot/iLQR settings.

### Training Pipeline

`train.py` orchestrates the following stages via [`crowd_nav/trainer/trainer.py`](../crowd_nav/trainer/trainer.py):

1. **Expert data collection** — the vectorized iLQR controller rolls out `il_episodes` trajectories in parallel (with a progress bar) and saves them to `logs/<experiment_name>/data/expert_ilqr.npz`.
2. **Behavior cloning** — the KinematicRL policy is pretrained on expert data for several epochs.
3. **DAgger** — the policy is iteratively refined with on-policy expert relabeling.
4. **PPO fine-tuning** — the pretrained policy is further optimized with proximal policy optimization.

### Inspect Training Curves

Use the built-in plotter to visualize reward curves from the monitor logs:

```python
from crowd_nav.helper.plotter import Plotter

Plotter.plot_reward("logs/kinematicrl_fast_robot_fixed_goal/monitor")
```

### Outputs

After training, the log directory contains:

```
logs/<experiment>/
├── backup/              # copies of the config files used
│   ├── policy.yaml
│   ├── robot_ilqr.yaml
│   ├── sim.yaml
│   └── train.yaml
├── data/
│   └── expert_ilqr.npz  # collected expert trajectories
├── models/
│   ├── imitation_PPO.zip
│   ├── best_model.zip   # best checkpoint during PPO
│   └── trained_PPO.zip  # final model
├── monitor/             # training reward curves
└── kinematicrl.log
```
