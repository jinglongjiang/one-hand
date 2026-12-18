import gymnasium as gym


class CurriculumLearningWrapper(gym.Wrapper):
    """Modify number of humans within the environment every given interval"""

    def __init__(self, env, interval: int, max_human_num: int):
        super().__init__(env)
        self.max_human_num = int(max_human_num)
        self.curr_human_num = self.env.unwrapped.human_num
        self._count = 0
        self._interval = int(interval)

    def reset(self, seed=None, options={"phase": "train", "test_case": None, "rule": "mixed"}):
        self._count += 1
        if self._count % self._interval == 0:
            self.curr_human_num += 1
            self.env.human_setter(min(self.curr_human_num, self.max_human_num))
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        return self.env.step(action)


class DomainRandWrapper(gym.Wrapper):
    """randomize the number of humans in the environment"""

    def __init__(self, env):
        super().__init__(env)

    def reset(self, seed=None, options={"phase": "train", "test_case": None, "rule": "mixed"}):
        self.env.human_setter()
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        return self.env.step(action)
