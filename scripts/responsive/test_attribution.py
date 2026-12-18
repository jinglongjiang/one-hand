from collections import deque
import numpy as np
from evaluate import attribution

r = np.array([0., 0., 0., 1., 0.])
h = np.array([[1., 0., -0.5, 0., .3]])
assert attribution(deque([(r, h)]), .25) == 'robot'
r[3] = 0
assert attribution(deque([(r, h)]), .25) == 'human'
h[0, 2] = 0
assert attribution(deque([(r, h)]), .25) == 'undetermined'
r[3] = .5
h[0, 2] = -.5
assert attribution(deque([(r, h)]), .25) == 'robot'
assert attribution(deque([(r, h)]), .25) == attribution([(r, h)], .25)
print('attribution boundary checks passed')
# More than 0.5 seconds: only the last two 0.25-second steps count.
far = np.array([0., 0., 0., 10., 0.])
stationary = np.array([0., 0., 0., 0., 0.])
human = np.array([[1., 0., -1., 0., .3]])
assert attribution([(far, human), (stationary, human), (stationary, human)], .25) == 'human'
# Select the closest human at the collision step, and track that human in the window.
others = np.array([[2., 0., 0., 0., .3], [1., 0., -1., 0., .3]])
assert attribution([(stationary, others)], .25) == 'human'
import chain
zeros = np.zeros((6, 5, 500), dtype=np.float32)
data = {arm: zeros.copy() for arm in chain.ARMS}
data['tsmaxcs'].fill(1)
ci = chain.stats(data, 'success', n=12)
for arm in chain.ARMS[1:]:
    for sample in ci[arm].values():
        assert sample['difference_pp'] == 100.
        assert sample['ci95_pp'] == [100., 100.]
print('paired bootstrap constant-difference check passed')
