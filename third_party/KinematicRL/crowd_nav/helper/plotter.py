import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3.common.results_plotter import load_results


class Plotter:
    palette = plt.cm.tab10

    @classmethod
    def plot_reward(cls, monitor_dir, window=50, color: int = 0):
        """
        Plot cumulative rewards stored under `monitor_dir` against million steps

        :param window: dynamic window size for smoothing the reward
        :param color: index for color palette
        """
        plt.style.use("seaborn-v0_8")
        data = load_results(monitor_dir)
        data = (
            data.groupby("index")
            .agg(reward_mean=("r", "mean"), reward_std=("r", "std"), episode_length=("l", "sum"))
            .reset_index()
        )
        data.fillna({"reward_std": 0}, inplace=True)
        data["total_timesteps"] = data["episode_length"].cumsum() / 1e6  # change to million steps
        data["reward_mean_smooth"] = data["reward_mean"].rolling(window=window).mean()
        data["reward_std_smooth"] = data["reward_std"].rolling(window=window).std()
        fig = plt.figure(figsize=(15, 6))
        ax = fig.add_subplot(111)
        ax.plot(data["total_timesteps"], data["reward_mean_smooth"], color=cls.palette(color))
        ax.fill_between(
            data["total_timesteps"],
            data["reward_mean_smooth"] - data["reward_std_smooth"],
            data["reward_mean_smooth"] + data["reward_std_smooth"],
            color=cls.palette(color),
            alpha=0.2,
        )
        ax.set_xlabel("million steps")
        ax.set_ylabel("cumulative reward")
        ax.grid(visible=True)
        plt.style.use("default")
        return ax, fig
