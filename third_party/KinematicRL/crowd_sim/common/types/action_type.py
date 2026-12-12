from typing import NamedTuple


class ActionXY(NamedTuple):
    vx: float
    vy: float


class ActionRot(NamedTuple):
    v: float
    w: float


class Holonomic(NamedTuple):
    vx: float
    vy: float
    ax: float
    ay: float


class NonHolonomic(NamedTuple):
    v: float
    w: float
    a: float
    alpha: float
