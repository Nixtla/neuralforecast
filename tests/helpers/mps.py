"""Helpers for the tests that exercise the MPS sampling path."""

import pytest
import torch

requires_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS is not available"
)


def args_on_mps(loss, batch=3, horizon=4):
    output = torch.randn(batch, horizon, loss.outputsize_multiplier, device="mps")
    loc = torch.full((batch, horizon, 1), 2.0, device="mps")
    scale = torch.ones(batch, horizon, 1, device="mps")
    distr_args = loss.scale_decouple(loss.domain_map(output), loc=loc, scale=scale)
    assert distr_args[0].device.type == "mps"
    return distr_args


def assert_on_mps(samples, sample_mean, quants):
    assert samples.device.type == "mps"
    assert sample_mean.device.type == "mps"
    assert quants.device.type == "mps"
