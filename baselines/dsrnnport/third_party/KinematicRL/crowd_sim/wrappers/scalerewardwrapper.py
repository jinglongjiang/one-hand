import gymnasium as gym


class ScaleRewardWrapper(gym.Wrapper):
    def __init__(self, env, reward_scale):
        super().__init__(env)
        self.reward_scale = reward_scale

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward * self.reward_scale, terminated, truncated, info

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def render(self, **kwargs):
        return self.env.render(**kwargs)
