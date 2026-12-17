from types import SimpleNamespace

import pytest
import torch

from neuralforecast.models.timellm import TimeLLM

# From: @marcopeix1, I think it's okay not to test TimeLLM for now.
# It needs to load an LLM, it's hard to fit in memory, it's pretty slow, so let's skip it for now.


@pytest.mark.parametrize("input_size", [6, 7, 25])
def test_calcute_lags_odd_and_even_input_size(input_size):
    torch.manual_seed(0)
    x_enc = torch.randn(2, input_size, 1)
    top_k = 5
    lags = TimeLLM.calcute_lags(SimpleNamespace(top_k=top_k), x_enc)

    # Circular autocorrelation over all input_size lags, computed directly.
    x = x_enc[..., 0]
    corr = torch.stack(
        [(x * torch.roll(x, shifts=-k, dims=1)).sum(dim=1) for k in range(input_size)],
        dim=1,
    )
    # Lags k and input_size - k have the same autocorrelation, so compare values.
    expected = torch.topk(corr, top_k, dim=-1).values
    assert lags.shape == (2, top_k)
    torch.testing.assert_close(corr.gather(1, lags), expected)
