"""Utility functions for initializing weights and biases."""

from contextlib import contextmanager
import math
import threading
import numpy as np
import torch
from scipy.stats import truncnorm

_SKIP_STATE = threading.local()
_TRUNCNORM_STD_2 = float(truncnorm.std(a=-2, b=2, loc=0, scale=1))


def _active_skip_list():
    stack = getattr(_SKIP_STATE, "stack", None)
    return stack[-1] if stack else None


@contextmanager
def skip_weight_init():
    """Defer slow truncated-normal weight initialization while loading a strict checkpoint.

    Yields a list of ``(tensor, scale, fan)`` tuples that were skipped so the
    caller can verify every skipped parameter was overwritten by the checkpoint
    and replay initialization for any uncovered tensor.
    """
    stack = getattr(_SKIP_STATE, "stack", None)
    if stack is None:
        stack = []
        _SKIP_STATE.stack = stack
    skipped = []
    stack.append(skipped)
    try:
        yield skipped
    finally:
        stack.pop()


def _prod(nums):
    out = 1
    for n in nums:
        out = out * n
    return out


def _calculate_fan(linear_weight_shape, fan="fan_in"):
    fan_out, fan_in = linear_weight_shape

    if fan == "fan_in":
        f = fan_in
    elif fan == "fan_out":
        f = fan_out
    elif fan == "fan_avg":
        f = (fan_in + fan_out) / 2
    else:
        raise ValueError("Invalid fan option")

    return f


def trunc_normal_init_(weights, scale=1.0, fan="fan_in"):
    skipped = _active_skip_list()
    if skipped is not None:
        skipped.append((weights, scale, fan))
        return
    shape = weights.shape
    f = _calculate_fan(shape, fan)
    scale = scale / max(1, f)
    a = -2
    b = 2
    std = math.sqrt(scale) / _TRUNCNORM_STD_2
    size = _prod(shape)
    samples = truncnorm.rvs(a=a, b=b, loc=0, scale=std, size=size)
    samples = np.reshape(samples, shape)
    with torch.no_grad():
        weights.copy_(torch.tensor(samples, device=weights.device))


def lecun_normal_init_(weights):
    trunc_normal_init_(weights, scale=1.0)


def he_normal_init_(weights):
    trunc_normal_init_(weights, scale=2.0)


def glorot_uniform_init_(weights):
    torch.nn.init.xavier_uniform_(weights, gain=1)


def final_init_(weights):
    with torch.no_grad():
        weights.fill_(0.0)


def gating_init_(weights):
    with torch.no_grad():
        weights.fill_(0.0)


def bias_init_zero_(bias):
    with torch.no_grad():
        bias.fill_(0.0)


def bias_init_one_(bias):
    with torch.no_grad():
        bias.fill_(1.0)


def normal_init_(weights):
    torch.nn.init.kaiming_normal_(weights, nonlinearity="linear")


def ipa_point_weights_init_(weights):
    with torch.no_grad():
        softplus_inverse_1 = 0.541324854612918
        weights.fill_(softplus_inverse_1)
