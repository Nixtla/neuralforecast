import pandas as pd
import pytest
import torch
from pytorch_lightning import Callback
from pytorch_lightning.callbacks import EarlyStopping

from neuralforecast.losses.pytorch import MSE, DistributionLoss
from neuralforecast.models import MLP
from neuralforecast.tsdataset import TimeSeriesDataset


@pytest.mark.parametrize(
    ("options", "expected_steps"),
    [
        ({}, []),
        ({"limit_val_batches": 1}, [0, 1, 2]),
        ({"callbacks": Callback()}, []),
        (
            {"callbacks": [EarlyStopping(monitor="ptl/val_loss", strict=False)]},
            [0, 1, 2],
        ),
        ({"enable_checkpointing": True}, [0, 1, 2]),
    ],
    ids=[
        "default",
        "explicit-limit",
        "unmonitored-callback",
        "early-stopping",
        "checkpointing",
    ],
)
def test_validation_schedule(setup_airplane_data, monkeypatch, options, expected_steps):
    train_df, _ = setup_airplane_data
    dataset = TimeSeriesDataset.from_df(train_df)[0]
    model = MLP(
        h=2,
        input_size=4,
        max_steps=2,
        val_check_steps=1,
        accelerator="cpu",
        logger=False,
        enable_progress_bar=False,
        **options,
    )
    calls = []
    validation_step = MLP.validation_step

    def record_step(self, batch, batch_idx):
        calls.append(self.global_step)
        return validation_step(self, batch, batch_idx)

    monkeypatch.setattr(MLP, "validation_step", record_step)
    model.fit(dataset, val_size=0)
    assert calls == expected_steps

    calls.clear()
    model.fit(dataset, val_size=2)
    assert calls == [0, 1, 2]
    assert [step for step, _ in model.valid_trajectories] == [1, 2]


@pytest.mark.parametrize("batch_size", [1, 2, 3])
@pytest.mark.parametrize("distribution", [False, True])
def test_validation_weights_windows(monkeypatch, batch_size, distribution):
    loss = DistributionLoss("Normal") if distribution else MSE()
    model = MLP(
        h=1,
        input_size=2,
        loss=loss,
        valid_loss=MSE(),
        inference_windows_batch_size=batch_size,
    )
    model.val_size = 3
    model.test_size = 0
    monkeypatch.setattr(model, "log", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        model,
        "forward",
        lambda batch: torch.zeros(
            len(batch["insample_y"]), 1, loss.outputsize_multiplier
        ),
    )
    batch = {
        "temporal": torch.tensor([[[0.0, 0.0, 0.0, 0.0, 3.0], [1, 1, 1, 1, 1]]]),
        "temporal_cols": pd.Index(["y", "available_mask"]),
        "y_idx": 0,
    }

    # The three windows have squared errors 0, 0 and 9.
    assert model.validation_step(batch, 0).item() == pytest.approx(3.0)
    assert model.validation_step_outputs[-1].tolist() == pytest.approx([9.0, 3.0])
