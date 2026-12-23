import numpy as np
import pandas as pd
import pytest
import torch

from neuralforecast.models import MLP, MLPMultivariate


@pytest.mark.parametrize("step", ["train", "val", "predict"])
@pytest.mark.parametrize("stride", [1, 3])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("multivariate", [False, True])
def test_deferred_windows_keep_samples_and_gradients(
    step, stride, weighted, multivariate
):
    n, length = 3, 24
    columns = ["y", "available_mask", "x"]
    if weighted:
        columns.insert(1, "sample_weight")
    temporal = torch.arange(n * len(columns) * length, dtype=torch.float64)
    temporal = temporal.reshape(n, len(columns), length) / 16
    temporal[:, columns.index("available_mask")] = 1
    temporal[0, columns.index("available_mask"), 4:7] = 0
    temporal[1, columns.index("available_mask"), 10:13] = 0
    if weighted:
        temporal[:, columns.index("sample_weight")] = torch.arange(length) % 4 + 1
    temporal.requires_grad_()
    batch = dict(
        temporal=temporal,
        temporal_cols=pd.Index(columns),
        static=torch.arange(n * 2, dtype=torch.float64).reshape(n, 2),
        static_cols=pd.Index(["a", "b"]),
    )
    kwargs = dict(
        h=3,
        input_size=4,
        step_size=stride,
        hist_exog_list=["x"],
        training_data_availability_threshold=[0.5, 0.5],
    )
    model = MLPMultivariate(n_series=n, **kwargs) if multivariate else MLP(**kwargs)
    model.val_size, model.test_size = 6, 3
    model.predict_step_size = stride
    # Build the materialized reference directly, independently of the model's
    # window creation and sampling helpers.
    if step == "train":
        values = torch.nn.functional.pad(temporal[:, :, :-9], (0, model.h))
    elif step == "val":
        values = temporal[:, :, -13:-3]
    else:
        values = temporal[:, :, -7:]
    reference = values.unfold(-1, model.input_size + model.h, stride)
    starts = reference.shape[2]
    if multivariate:
        reference = reference.permute(2, 3, 1, 0)
        reference_static = batch["static"]
    else:
        reference = reference.permute(0, 2, 3, 1).flatten(0, 1).unsqueeze(-1)
        reference_static = batch["static"].repeat_interleave(starts, dim=0)
    reference_cols = batch["temporal_cols"]
    reference_weights = None
    if step == "train" and weighted:
        weight_idx = reference_cols.get_loc("sample_weight")
        reference_weights = reference[:, model.input_size :, weight_idx : weight_idx + 1].mean(1)
        reference = reference[:, :, [i for i in range(len(columns)) if i != weight_idx]]
        reference_cols = reference_cols.delete(weight_idx)
    if step == "train":
        mask = reference[:, :, reference_cols.get_loc("available_mask")]
        valid = (mask[:, : model.input_size].sum((1, 2)) >= max(1, int(model.input_size * 0.5 * model.n_series))) & (
            mask[:, model.input_size :].sum((1, 2)) >= max(1, int(model.h * 0.5 * model.n_series))
        )
        valid = valid.nonzero().squeeze(-1)
    else:
        valid = torch.arange(len(reference))
    deferred = model._create_windows(batch, step)
    assert reference_cols.equals(deferred[-1])
    torch.testing.assert_close(valid, deferred[3], rtol=0, atol=0)
    if not multivariate:
        # The deferred view owns only the underlying series, never all windows.
        assert deferred[0].ndim == 5
        assert (
            deferred[0].untyped_storage().nbytes()
            <= n * len(columns) * (length + model.h) * 8
        )
    idxs = torch.tensor([len(valid) - 1, 0, 0, len(valid) // 2])
    selected = valid[idxs]
    samples = [dict(
        temporal=reference[selected],
        static=reference_static if multivariate else reference_static[selected],
        sample_weight=None if reference_weights is None else reference_weights[selected],
    )]
    windows, static, static_cols, valid, weights, cols = deferred
    samples.append(model._sample_windows(
        windows, static, static_cols, cols, idxs, valid, weights
    ))
    for key in ["temporal", "static", "sample_weight"]:
        if samples[0][key] is None:
            assert samples[1][key] is None
        else:
            torch.testing.assert_close(samples[0][key], samples[1][key], rtol=0, atol=0)
    objectives = [s["temporal"].square().sum() for s in samples]
    if samples[0]["sample_weight"] is not None:
        objectives = [
            value + sample["sample_weight"].square().sum()
            for value, sample in zip(objectives, samples)
        ]
    grads = [
        torch.autograd.grad(value, temporal, retain_graph=True)[0]
        for value in objectives
    ]
    torch.testing.assert_close(grads[0], grads[1], rtol=0, atol=0)


def test_training_does_not_materialize_all_windows(monkeypatch):
    n, length, lookback, h = 8, 512, 48, 12
    rng = np.random.default_rng(12)
    df = pd.DataFrame(
        dict(
            unique_id=np.repeat(np.arange(n), length),
            ds=np.tile(np.arange(length), n),
            y=rng.normal(size=n * length),
        )
    )
    from neuralforecast.tsdataset import TimeSeriesDataset, TimeSeriesDataModule

    dataset, *_ = TimeSeriesDataset.from_df(df)
    batch = next(iter(TimeSeriesDataModule(dataset, batch_size=n).train_dataloader()))
    model = MLP(h=h, input_size=lookback, windows_batch_size=16)
    model.val_size = model.test_size = 0
    sample = model._sample_windows
    storage = []

    def record(windows_temporal, **kwargs):
        storage.append(windows_temporal.untyped_storage().nbytes())
        return sample(windows_temporal=windows_temporal, **kwargs)

    monkeypatch.setattr(model, "_sample_windows", record)
    loss = model.training_step(batch, 0)
    assert torch.isfinite(loss)
    assert storage[0] <= n * 2 * (length + h) * 4


def test_batch_padding_keeps_training_windows():
    from neuralforecast.tsdataset import TimeSeriesDataModule, TimeSeriesDataset

    lengths = {"a_short": 10, "b_long": 40}
    df = pd.concat(
        pd.DataFrame(
            {
                "unique_id": uid,
                "ds": np.arange(n),
                "y": np.arange(1.0, n + 1),
            }
        )
        for uid, n in lengths.items()
    )
    dataset, *_ = TimeSeriesDataset.from_df(df)
    loader = TimeSeriesDataModule(
        dataset, batch_size=1, shuffle_train=False
    ).train_dataloader()
    batch = next(iter(loader))  # only the short series
    assert batch["temporal"].shape[-1] == lengths["a_short"]

    # Reference: the same series padded to the dataset's longest series.
    full = {k: v for k, v in batch.items() if k != "max_size"}
    full["temporal"] = torch.nn.functional.pad(
        batch["temporal"], (dataset.max_size - lengths["a_short"], 0)
    )

    model = MLP(h=3, input_size=6)

    def train_windows(b):
        windows, static, static_cols, cond, _, cols = model._create_windows(
            b, step="train"
        )
        idxs = torch.arange(len(cond))
        sampled = model._sample_windows(windows, static, static_cols, cols, idxs, cond)
        return sampled["temporal"]

    torch.testing.assert_close(train_windows(batch), train_windows(full))


@pytest.mark.parametrize("step_size", [1, 2, 3, 7])
@pytest.mark.parametrize("start_padding_enabled", [False, True])
@pytest.mark.parametrize("short_len,long_len", [(10, 40), (10, 41), (10, 14)])
def test_batch_padding_keeps_training_windows_with_step_size(
    step_size, start_padding_enabled, short_len, long_len
):
    from neuralforecast.tsdataset import TimeSeriesDataModule, TimeSeriesDataset

    lengths = {"a_short": short_len, "b_long": long_len}
    df = pd.concat(
        pd.DataFrame(
            {
                "unique_id": uid,
                "ds": np.arange(n),
                "y": np.arange(1.0, n + 1),
            }
        )
        for uid, n in lengths.items()
    )
    dataset, *_ = TimeSeriesDataset.from_df(df)
    loader = TimeSeriesDataModule(
        dataset, batch_size=1, shuffle_train=False
    ).train_dataloader()
    batch = next(iter(loader))
    assert batch["temporal"].shape[-1] == short_len

    full = {k: v for k, v in batch.items() if k != "max_size"}
    full["temporal"] = torch.nn.functional.pad(
        batch["temporal"], (dataset.max_size - short_len, 0)
    )

    model = MLP(
        h=3,
        input_size=6,
        step_size=step_size,
        start_padding_enabled=start_padding_enabled,
    )

    def train_windows(b, check_storage=False):
        windows, static, static_cols, cond, _, cols = model._create_windows(
            b, step="train"
        )
        if check_storage:
            max_len = short_len + (model.input_size - 1) + (step_size - 1) + model.h
            assert windows.untyped_storage().nbytes() <= 1 * 2 * max_len * 4
            if long_len >= 40:
                assert (
                    windows.untyped_storage().nbytes()
                    < 1 * 2 * (long_len + model.h) * 4
                )
        idxs = torch.arange(len(cond))
        sampled = model._sample_windows(windows, static, static_cols, cols, idxs, cond)
        return sampled["temporal"]

    torch.testing.assert_close(
        train_windows(batch, check_storage=True), train_windows(full)
    )


@pytest.mark.parametrize("start_padding_enabled", [False, True])
def test_batch_padding_keeps_training_windows_with_val_test_and_sample_weight(
    start_padding_enabled,
):
    from neuralforecast.tsdataset import TimeSeriesDataModule, TimeSeriesDataset

    lengths = {"a_short": 14, "b_long": 41}
    df = pd.concat(
        pd.DataFrame(
            {
                "unique_id": uid,
                "ds": np.arange(n),
                "y": np.arange(1.0, n + 1),
                "sample_weight": np.arange(1.0, n + 1) / 10.0,
            }
        )
        for uid, n in lengths.items()
    )
    dataset, *_ = TimeSeriesDataset.from_df(df)
    loader = TimeSeriesDataModule(
        dataset, batch_size=1, shuffle_train=False
    ).train_dataloader()
    batch = next(iter(loader))

    full = {k: v for k, v in batch.items() if k != "max_size"}
    full["temporal"] = torch.nn.functional.pad(
        batch["temporal"], (dataset.max_size - lengths["a_short"], 0)
    )

    model = MLP(
        h=3,
        input_size=6,
        step_size=3,
        start_padding_enabled=start_padding_enabled,
    )
    model.val_size, model.test_size = 4, 2

    def train_sample(b):
        windows, static, static_cols, cond, weights, cols = model._create_windows(
            b, step="train"
        )
        idxs = torch.arange(len(cond))
        return model._sample_windows(
            windows, static, static_cols, cols, idxs, cond, weights
        )

    sb, sf = train_sample(batch), train_sample(full)
    torch.testing.assert_close(sb["temporal"], sf["temporal"])
    torch.testing.assert_close(sb["sample_weight"], sf["sample_weight"])


@pytest.mark.parametrize("step_size", [1, 2, 3])
@pytest.mark.parametrize("short_len,long_len", [(12, 40), (10, 14)])
def test_batch_padding_keeps_val_windows(step_size, short_len, long_len):
    from neuralforecast.tsdataset import TimeSeriesDataModule, TimeSeriesDataset

    lengths = {"a_short": short_len, "b_long": long_len}
    df = pd.concat(
        pd.DataFrame(
            {
                "unique_id": uid,
                "ds": np.arange(n),
                "y": np.arange(1.0, n + 1),
            }
        )
        for uid, n in lengths.items()
    )
    dataset, *_ = TimeSeriesDataset.from_df(df)
    loader = TimeSeriesDataModule(dataset, valid_batch_size=1).val_dataloader()
    batch = next(iter(loader))
    assert batch["temporal"].shape[-1] == short_len

    full = {k: v for k, v in batch.items() if k != "max_size"}
    full["temporal"] = torch.nn.functional.pad(
        batch["temporal"], (dataset.max_size - short_len, 0)
    )

    model = MLP(h=2, input_size=6, step_size=step_size)
    model.val_size, model.test_size = 8, 2

    def val_windows(b):
        windows, static, static_cols, cond, _, cols = model._create_windows(
            b, step="val"
        )
        idxs = torch.arange(len(cond))
        sampled = model._sample_windows(windows, static, static_cols, cols, idxs, cond)
        return sampled["temporal"]

    torch.testing.assert_close(val_windows(batch), val_windows(full))


def test_fit_valid_loss_independent_of_valid_batch_size():
    # Validation loss is weighted by window count and all validation windows
    # here share the same outsample mask count, so valid_batch_size must not
    # alter valid_trajectories.
    from neuralforecast import NeuralForecast

    lengths = {"a": 12, "b": 13, "c": 41}
    df = pd.concat(
        pd.DataFrame(
            {
                "unique_id": uid,
                "ds": np.arange(n),
                "y": np.arange(1.0, n + 1),
            }
        )
        for uid, n in lengths.items()
    )

    trajectories = {}
    for valid_batch_size in [1, 3]:
        nf = NeuralForecast(
            models=[
                MLP(
                    h=2,
                    input_size=6,
                    step_size=3,
                    start_padding_enabled=True,
                    max_steps=2,
                    val_check_steps=2,
                    # Avoid StepLR float step_size error on torch 2.16 (PR #1858).
                    num_lr_decays=1,
                    batch_size=3,
                    valid_batch_size=valid_batch_size,
                    random_seed=42,
                    accelerator="cpu",
                    logger=False,
                    enable_progress_bar=False,
                    enable_checkpointing=False,
                )
            ],
            freq=1,
        )
        nf.fit(df, val_size=8)
        trajectories[valid_batch_size] = nf.models[0].valid_trajectories

    assert len(trajectories[1]) == len(trajectories[3]) == 1
    assert trajectories[1][0][0] == trajectories[3][0][0] == 2
    assert trajectories[1][0][1] == pytest.approx(
        trajectories[3][0][1], rel=1e-6, abs=1e-6
    )
