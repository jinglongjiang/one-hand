import torch
import numpy as np
import torch.nn as nn
from functools import partial


def is_psd(mat):
    eigenvalues = np.linalg.eigvalsh(mat)
    return np.all(eigenvalues >= 0)


def kl_full_gaussians(mean1, cov1, mean2, cov2):
    """Compute the KL divergence between two full-covariance Gaussian distributions.
    :param mean1: Mean of the network policy,
        shape (batch_size, action_size)
    :param cov1: Covariance of the network policy,
        shape (batch_size, action_size, action_size)
    :param mean2: Mean of the iLQR policy,
        shape (batch_size, 2)
    :param cov2: Covariance of the iLQR policy,
        shape (batch_size, 2, 2)
    :return: KL divergence between the two Gaussians
    """
    d = mean1.shape[1]
    cov2_inv = torch.inverse(cov2)
    tr = torch.einsum("bij,bjk->bik", cov2_inv, cov1).diagonal(dim1=-2, dim2=-1).sum(-1)
    diff = mean2 - mean1
    quadratic = torch.einsum("bi,bij,bj->b", diff, cov2_inv, diff)
    log_det_term = torch.logdet(cov2) - torch.logdet(cov1)
    kl_div = 0.5 * (tr + quadratic - d + log_det_term)
    return kl_div.mean()


def kl_diag_gaussians(ref_mean, ref_std, mean, std):
    """Compute KL divergence among batches
    :param std1: standard deviation on the diagonal (not squared)
    """
    kl_div = (std / ref_std).log() + (ref_std**2 + (ref_mean - mean) ** 2) / (2.0 * std**2) - 0.5
    return kl_div.sum(dim=-1).mean()


def initWeights(module: nn.Module, gain: float = 1.414):
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            module.bias.data.fill_(0.0)


def build_mlp(layer_shape: tuple, activation, output_activation):
    """build net with for loop"""
    layers = []
    for j in range(len(layer_shape) - 1):
        act = activation if j < len(layer_shape) - 2 else output_activation
        layers += [
            nn.Linear(layer_shape[j], layer_shape[j + 1]).apply(partial(initWeights)),
            act(),
        ]
    return nn.Sequential(*layers)
