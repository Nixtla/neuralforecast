"""The training step must not read device values on the host (#1706).

On CUDA/MPS each such read blocks until the device catches up. CPU has no
sync to measure, so these tests forbid the Python calls that cause one.
"""

from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest
import torch

from neuralforecast.models import MLP, MLPMultivariate
from neuralforecast.tsdataset import TimeSeriesDataModule, TimeSeriesDataset


@contextmanager
def no_host_reads(monkeypatch):
    def forbidden(name):
        def raise_(*args, **kwargs):
            raise AssertionError(f"host-device sync: Tensor.{name}")

        return raise_

    with monkeypatch.context() as m:
        for name in ["item", "tolist", "__bool__", "__float__", "__int__", "nonzero"]:
            m.setattr(torch.Tensor, name, forbidden(name))
        m.setattr(torch, "nonzero", forbidden("nonzero"))
        yield


def _batch(n_series, length=60):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        dict(
            unique_id=np.repeat(np.arange(n_series), length),
            ds=np.tile(np.arange(length), n_series),
            y=rng.normal(size=n_series * length),
        )
    )
    dataset, *_ = TimeSeriesDataset.from_df(df)
    loader = TimeSeriesDataModule(dataset, batch_size=n_series).train_dataloader()
    return next(iter(loader))


@pytest.mark.parametrize("multivariate", [False, True])
@pytest.mark.parametrize("scaler_type", ["standard", "robust", "minmax"])
def test_training_step_has_no_host_reads(monkeypatch, multivariate, scaler_type):
    kwargs = dict(h=6, input_size=12, scaler_type=scaler_type, windows_batch_size=8)
    model = MLPMultivariate(n_series=3, **kwargs) if multivariate else MLP(**kwargs)
    model.val_size = model.test_size = 0
    batch = _batch(3)
    with no_host_reads(monkeypatch):
        model.training_step(batch, 0)
    model._flush_train_losses()
    assert len(model.train_trajectories) == 1
    assert np.isfinite(model.train_trajectories[0][1])


def test_embedding_lookup_has_no_host_reads(monkeypatch):
    model = MLP(h=6, input_size=12)
    emb = torch.nn.Embedding(4, 3)
    with no_host_reads(monkeypatch):
        out = model._lookup_embedding(emb, torch.tensor([1, 2]))
    torch.testing.assert_close(out, emb(torch.tensor([1, 2])))


@pytest.mark.parametrize("n_valid", [0, 3, 10])
def test_sample_valid_windows(n_valid):
    valid = torch.zeros(20, dtype=torch.bool)
    valid[torch.randperm(20)[:n_valid]] = True
    idxs = MLP._sample_valid_windows(valid, 5)
    assert idxs.shape == (5,)
    if n_valid == 0:
        return
    assert valid[idxs].all()
    # Valid windows are drawn without replacement while there are enough.
    assert len(set(idxs.tolist())) == min(5, n_valid)


def test_no_windows_still_raises():
    model = MLP(h=6, input_size=12, windows_batch_size=8)
    model.val_size = model.test_size = 0
    batch = _batch(2)
    mask_idx = batch["temporal_cols"].get_loc("available_mask")
    batch["temporal"][:, mask_idx] = 0
    model.training_step(batch, 0)
    with pytest.raises(Exception, match="No windows available for training"):
        model._flush_train_losses()
