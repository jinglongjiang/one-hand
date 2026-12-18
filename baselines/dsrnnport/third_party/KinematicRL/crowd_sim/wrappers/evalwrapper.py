import gymnasium as gym


class EvalEnvWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)

    def reset(self, phase, test_case=None, seed=None, rule="mixed"):
        """set env to phase `val` or `test` for evaluation, using fixed rule for human generation"""
        return self.env.reset(seed=seed, options={"phase": phase, "test_case": test_case, "rule": rule})

    def step(self, action):
        return self.env.step(action)

    def render(self, **kwargs):
        return self.env.render(**kwargs)
