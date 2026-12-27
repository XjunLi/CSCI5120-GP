"""Published 1,080-cell ordering, using the shared training implementation."""
from itertools import product

import torch

from lab.protocol import allowed, training_config
from lab.trainer import build_model as build

__all__ = ["axes", "build", "design", "torch"]
axes = allowed("blocks_wide", "team")


def design(profile="team"):
    return [training_config("blocks_wide", profile, dict(zip(axes, values)))
            for values in product(*axes.values())]
