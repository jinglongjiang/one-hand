import gymnasium as gym

from .actionwrapper import NormalizeActionWrapper
from .obswrapper import PastObsStackingWrapper, ValidHumanMaskWrapper
from .domainrandwrapper import CurriculumLearningWrapper, DomainRandWrapper


# make every wrapper parameter-less (except for env), this is done for convenient applying of wrappers
def curriculumWrapper_fn(interval: int, max_human_num: int):
    def _init(env: gym.Env):
        return CurriculumLearningWrapper(env, interval, max_human_num)

    return _init


def pastObsWrapper_fn(n_past: int):
    def _init(env: gym.Env):
        return PastObsStackingWrapper(env, n_past)

    return _init


def validHumanMaskWrapper_fn():
    def _init(env: gym.Env):
        return ValidHumanMaskWrapper(env)

    return _init


def normalizeActionsWrapper_fn():
    def _init(env: gym.Env):
        return NormalizeActionWrapper(env)

    return _init


def domainRandWrapper_fn():
    def _init(env: gym.Env):
        return DomainRandWrapper(env)

    return _init


__all__ = [
    "curriculumWrapper_fn",
    "pastObsWrapper_fn",
    "validHumanMaskWrapper_fn",
    "normalizeActionsWrapper_fn",
    "domainRandWrapper_fn",
]
