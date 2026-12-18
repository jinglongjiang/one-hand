"""Illustrate one synthetic state using the trained tsmaxcs spatial and temporal attention."""
from pathlib import Path
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mech

out = Path(__file__).parent
torch.set_num_threads(1)
pol, ck = mech.load(mech.RUNS['tsmaxcs'][0], 'tsmaxcs')
enc = pol.features_extractor
x, _ = mech.synthetic(1, 0)
obs = x[15][:1]
weights = {}
def capture(name):
    def hook(module, args, result):
        weights[name] = result[1].detach().cpu().numpy()
    return hook
hooks = [enc.temporal_encoder.attention.register_forward_hook(capture('temporal')),
         enc.spatial_encoder.attention.register_forward_hook(capture('spatial'))]
with torch.no_grad():
    reference = pol._predict(torch.as_tensor(obs), deterministic=True).numpy()
for hook in hooks:
    hook.remove()
with torch.no_grad():
    assert np.allclose(reference, pol._predict(torch.as_tensor(obs), deterministic=True).numpy(), atol=1e-6)
temporal = weights['temporal'][0]
spatial = weights['spatial'][0, :16, :16]
assert temporal.shape == (4, 4) and spatial.shape == (16, 16)
assert np.allclose(temporal.sum(axis=-1), 1, atol=1e-6) and np.allclose(spatial.sum(axis=-1), 1, atol=1e-6)
assert np.allclose(np.triu(temporal, 1), 0, atol=1e-6)
fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
for ax, matrix, title, xlabel, ylabel in [(axes[0], temporal, 'Temporal: person 0 (danger)', 'key frame', 'query frame'), (axes[1], spatial, 'Spatial: 16 valid people', 'key person', 'query person')]:
    im = ax.imshow(matrix, cmap='viridis', vmin=0, vmax=1, interpolation='nearest')
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    fig.colorbar(im, ax=ax, fraction=.046)
fig.suptitle('tsmaxcs s101: synthetic example, head-averaged attention')
fig.savefig(out / 'ts-attention-example.png', dpi=160)
np.savez_compressed(out / 'ts-attention-example.npz', obs=obs, temporal=temporal, spatial=spatial, action=reference)
(out / 'ts-attention-example.json').write_text(json.dumps({'family':'tsmaxcs','seed':101,'checkpoint':str(mech.RUNS['tsmaxcs'][0] / ck),'state':'synthetic(n_cfg=1, seed=0), k=15; person 0 danger, 1–15 distant','temporal':'person 0, four frames, query rows, key columns','spatial':'16 valid people, query rows, key columns','attention':'mean over heads; raw softmax weights, not feature contribution or causal importance'},indent=2)+'\n')
print('saved', out / 'ts-attention-example.png', 'shapes', temporal.shape, spatial.shape)
