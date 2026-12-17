"""Regression tests for multi-device training of multivariate models.

Multivariate models need all series in every batch, so we shard the
time-windows across devices instead of the series.
"""
import types
import weakref

import numpy as np
import pandas as pd
import pytest
import pytorch_lightning as pl
import torch
from torch.utils.data import RandomSampler, SequentialSampler

from neuralforecast import NeuralForecast
from neuralforecast.losses.pytorch import MAE
from neuralforecast.models import NHITS, SOFTS, MLPMultivariate, TSMixer
from neuralforecast.tsdataset import (
    TimeSeriesDataModule,
    TimeSeriesDataset,
    TimeSeriesLoader,
    _FullPanelLoader,
    _MultivariateTimeSeriesDataModule,
)

MULTIVARIATE_MODELS = [TSMixer, MLPMultivariate, SOFTS]


def _model_kwargs(model_cls, **overrides):
    kwargs = {"h": 2, "input_size": 4, "max_steps": 1}
    if model_cls in MULTIVARIATE_MODELS:
        kwargs["n_series"] = 3
    kwargs.update(overrides)
    return kwargs


def _fake_trainer(world_size, global_rank):
    return types.SimpleNamespace(world_size=world_size, global_rank=global_rank)


class TestShardMultivariateWindows:
    def test_windows_are_partitioned_disjointly_across_ranks(self):
        fc = torch.arange(10)
        shards = []
        for rank in range(3):
            model = TSMixer(**_model_kwargs(TSMixer))
            model._trainer = _fake_trainer(world_size=3, global_rank=rank)
            shards.append(model._shard_multivariate_windows(fc))
        # every window assigned exactly once, no overlap
        assert torch.equal(torch.cat(shards).sort().values, fc)
        assert sum(len(s) for s in shards) == len(fc)

    def test_fallback_when_fewer_windows_than_devices(self):
        # No rank may end up with an empty batch (would deadlock DDP).
        model = TSMixer(**_model_kwargs(TSMixer))
        model._trainer = _fake_trainer(world_size=4, global_rank=2)
        fc = torch.arange(3)
        assert torch.equal(model._shard_multivariate_windows(fc), fc)

    @pytest.mark.parametrize(
        "model_cls, trainer",
        [
            (TSMixer, None),  # no trainer attached
            (TSMixer, _fake_trainer(world_size=1, global_rank=0)),  # single device
            (NHITS, _fake_trainer(world_size=2, global_rank=1)),  # univariate
        ],
    )
    def test_returns_all_windows_when_sharding_not_applicable(self, model_cls, trainer):
        model = model_cls(**_model_kwargs(model_cls))
        if trainer is not None:
            model._trainer = trainer
        fc = torch.arange(10)
        assert torch.equal(model._shard_multivariate_windows(fc), fc)


def _make_df(n_series=4, length=60):
    rng = np.random.default_rng(0)
    dates = pd.date_range("2020-01-01", periods=length, freq="15min")
    return pd.concat(
        [
            pd.DataFrame(
                {"unique_id": f"s{i}", "ds": dates, "y": rng.standard_normal(length).cumsum()}
            )
            for i in range(n_series)
        ],
        ignore_index=True,
    )


@pytest.mark.parametrize("model_cls", [NHITS, TSMixer, MLPMultivariate])
@pytest.mark.parametrize("shuffle", [None, True, False])
def test_fit_series_order(model_cls, shuffle, tmp_path):
    orders, samplers = [], []

    class RecordOrder(pl.Callback):
        def on_train_start(self, trainer, pl_module):
            samplers.append(trainer.train_dataloader.sampler)

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            orders.append(batch["temporal"][:, batch["y_idx"], -1].clone())

    df = _make_df(n_series=3, length=12)
    kwargs = {} if shuffle is None else {"dataloader_kwargs": {"shuffle": shuffle}}
    model = model_cls(
        **_model_kwargs(model_cls, max_steps=3),
        batch_size=3,
        accelerator="cpu",
        devices=1,
        callbacks=[RecordOrder()],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
        **kwargs,
    )
    nf = NeuralForecast(models=[model], freq="15min")
    nf.fit(df)

    # Training shuffles the series by default, multivariate models included.
    expected_shuffle = True if shuffle is None else shuffle
    sampler_cls = RandomSampler if expected_shuffle else SequentialSampler
    assert len(samplers) == 1
    assert isinstance(samplers[0], sampler_cls)
    if not expected_shuffle:
        expected = torch.tensor(df.groupby("unique_id")["y"].last().to_numpy())
        assert len(orders) == 3
        for order in orders:
            torch.testing.assert_close(order, expected.float())


def _ragged_dataset():
    # Series of different lengths, so the panel is padded, plus static features.
    df = _make_df(n_series=6, length=20)
    offsets = pd.to_timedelta(df["unique_id"].str[1:].astype(int) * 15, unit="min")
    df = df[df["ds"] >= df["ds"].min() + offsets]
    static = pd.DataFrame({"unique_id": [f"s{i}" for i in range(6)], "region": range(6)})
    dataset, *_ = TimeSeriesDataset.from_df(df, static_df=static)
    return dataset


@pytest.mark.parametrize("shuffle", [True, False])
def test_full_panel_loader_matches_ordinary_loader(shuffle):
    dataset = _ragged_dataset()
    n_epochs = 4

    def run(loader):
        torch.manual_seed(0)
        batches = [batch for _ in range(n_epochs) for batch in loader]
        return batches, torch.get_rng_state()

    expected, expected_state = run(
        TimeSeriesLoader(dataset, batch_size=6, shuffle=shuffle)
    )
    actual, actual_state = run(
        _FullPanelLoader(dataset, device="cpu", batch_size=6, shuffle=shuffle)
    )

    assert len(actual) == len(expected) == n_epochs
    for got, want in zip(actual, expected):
        assert got.keys() == want.keys()
        for key in want:
            if torch.is_tensor(want[key]):
                torch.testing.assert_close(got[key], want[key], rtol=0, atol=0)
            else:
                assert np.array_equal(got[key], want[key])
    torch.testing.assert_close(actual_state, expected_state, rtol=0, atol=0)
    orders = {tuple(batch["static"].flatten().tolist()) for batch in actual}
    assert (len(orders) > 1) is shuffle


@pytest.mark.parametrize("model_cls", [TSMixer, MLPMultivariate])
def test_cached_panel_fit_matches_ordinary_loader(model_cls, monkeypatch, tmp_path):
    df = _make_df(n_series=3, length=40)
    reads = []
    getitem = TimeSeriesDataset.__getitem__

    def record_read(dataset, index):
        reads.append(index)
        return getitem(dataset, index)

    monkeypatch.setattr(TimeSeriesDataset, "__getitem__", record_read)

    def fit_predict():
        reads.clear()
        model = model_cls(
            **_model_kwargs(model_cls, max_steps=10),
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            default_root_dir=tmp_path,
        )
        nf = NeuralForecast(models=[model], freq="15min")
        nf.fit(df)
        return nf.predict(), len(reads)

    cached, cached_reads = fit_predict()
    monkeypatch.setattr(
        _MultivariateTimeSeriesDataModule,
        "train_dataloader",
        TimeSeriesDataModule.train_dataloader,
    )
    ordinary, ordinary_reads = fit_predict()

    # The cache reads each series once; the ordinary loader reads them every step.
    assert cached_reads < ordinary_reads
    pd.testing.assert_frame_equal(cached, ordinary)


def test_multivariate_panel_is_built_once_per_fit(monkeypatch, tmp_path):
    reads = []
    getitem = TimeSeriesDataset.__getitem__

    def record_read(dataset, index):
        reads.append(index)
        return getitem(dataset, index)

    monkeypatch.setattr(TimeSeriesDataset, "__getitem__", record_read)
    panels = []
    cached = []

    class InspectPanel(pl.Callback):
        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            # The static feature is the series id, so it gives each step's order.
            ids = batch["static"].flatten().long()
            assert sorted(ids.tolist()) == [0, 1, 2]
            panels.append(batch["temporal"][ids.argsort()].clone())
            if trainer.global_step == 0:
                panel = trainer.train_dataloader._panel
                cached.extend(weakref.ref(panel[key]) for key in ("temporal", "static"))
            # A training callback may transform the current batch in place.
            batch["temporal"][:, batch["y_idx"]] += 1
            batch["static"].zero_()

    model = MLPMultivariate(
        **_model_kwargs(MLPMultivariate, max_steps=3),
        batch_size=3,
        accelerator="cpu",
        devices=1,
        callbacks=[InspectPanel()],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
    )
    nf = NeuralForecast(models=[model], freq="15min")
    df = _make_df(n_series=3, length=12).iloc[1:]
    static = pd.DataFrame({"unique_id": df["unique_id"].unique(), "region": range(3)})
    for offset in (0, 10):
        reads.clear()
        panels.clear()
        cached.clear()
        frame = df.assign(y=df["y"] + offset)
        nf.fit(frame, static_df=static)
        assert cached and all(ref() is None for ref in cached)
        assert reads == [0, 1, 2]
        assert len(panels) == 3
        expected = torch.tensor(frame.groupby("unique_id")["y"].last().to_numpy())
        torch.testing.assert_close(panels[0][:, 0, -1], expected.float())
        for panel in panels[1:]:
            torch.testing.assert_close(panel, panels[0])


@pytest.mark.parametrize("model_cls", MULTIVARIATE_MODELS)
def test_multivariate_trains_on_multi_process_ddp(model_cls):
    """Multivariate models train on >1 device without crashing.

    CPU multi-process DDP (gloo) reproduces the same batch-sharding as
    multi-GPU, so no GPU is required.
    """
    if not torch.distributed.is_gloo_available():
        pytest.skip("gloo backend required for CPU DDP")
    df = _make_df()
    n_series = df["unique_id"].nunique()
    model = model_cls(
        **_model_kwargs(model_cls, n_series=n_series, max_steps=2),
        batch_size=n_series,
        loss=MAE(),
        accelerator="cpu",
        devices=2,
        strategy="ddp_spawn",
    )
    nf = NeuralForecast(models=[model], freq="15min")
    nf.fit(df=df)


def test_validation_loss_is_window_count_weighted():
    """on_validation_epoch_end combines batches/devices weighted by window
    count, not as an unweighted mean of per-batch means.

    Two batches with means 2.0 (3 windows) and 4.0 (1 window) must yield the
    weighted mean 2.5, not the unweighted mean-of-means 3.0.
    """
    model = NHITS(**_model_kwargs(NHITS))
    model.val_size = 2
    model.log = lambda *args, **kwargs: None
    model.all_gather = lambda t: t.unsqueeze(0)  # single-device passthrough
    model.validation_step_outputs = [
        torch.tensor([6.0, 3.0]),  # loss_sum=6 over 3 windows -> mean 2.0
        torch.tensor([4.0, 1.0]),  # loss_sum=4 over 1 window  -> mean 4.0
    ]

    model.on_validation_epoch_end()

    _, avg_loss = model.valid_trajectories[-1]
    assert avg_loss == pytest.approx(2.5)


@pytest.mark.parametrize("model_cls", [NHITS, SOFTS])
def test_validation_runs_on_multi_process_ddp(model_cls):
    """Validation completes on >1 device without hanging or crashing.

    Exercises the all_gather in on_validation_epoch_end and the window
    sharding added to validation_step for both univariate and multivariate
    models.
    """
    if not torch.distributed.is_gloo_available():
        pytest.skip("gloo backend required for CPU DDP")
    df = _make_df()
    n_series = df["unique_id"].nunique()
    model = model_cls(
        **_model_kwargs(model_cls, n_series=n_series, max_steps=2),
        batch_size=n_series,
        loss=MAE(),
        accelerator="cpu",
        devices=2,
        strategy="ddp_spawn",
    )
    nf = NeuralForecast(models=[model], freq="15min")
    nf.fit(df=df, val_size=4)
