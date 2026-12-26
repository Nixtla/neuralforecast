import pytest
import torch

from experiments.torch_compile_cuda.run_experiment import (
    compare,
    inputs,
    make_model,
    panel,
    prepare_batches,
    relative_error,
    summarize,
    train_step,
)


def test_chronological_split():
    train, held_out = panel()
    assert train.shape == (8, 488)
    assert held_out.shape == (8, 24)
    assert train.numel() == 3904 and held_out.numel() == 192
    # generate_series adds noise in [0, 0.5) to a weekly cycle.
    expected = torch.arange(4096).reshape(8, 512) % 7
    assert torch.equal(torch.cat([train, held_out], dim=1).floor(), expected)


@pytest.mark.parametrize("name", ["NHITS", "TSMixerx", "PatchTST"])
def test_batches_and_eager_step(name):
    model = make_model(name, 4)
    train, held_out = panel()
    batches, test = prepare_batches(train, held_out, model.MULTIVARIATE, 4)
    again, _ = prepare_batches(train, held_out + 1, model.MULTIVARIATE, 4)
    assert torch.equal(batches, again)
    assert batches.shape == (121, 4, 120, 8 if model.MULTIVARIATE else 1)
    targets = test[0, -24:].T if model.MULTIVARIATE else test[:, -24:, 0]
    assert torch.equal(targets, held_out)

    optimizer = model.configure_optimizers()["optimizer"]
    output, loss = train_step(model, model.forward, optimizer, batches[0], False)
    assert output.shape == batches[0, :, 96:].shape
    assert torch.isfinite(output).all() and torch.isfinite(loss)
    assert any(p.grad is not None for p in model.parameters())

    with torch.no_grad():
        forecast = model.eval()(inputs(test))
    assert forecast.shape == test[:, 96:].shape
    assert torch.isfinite((forecast - test[:, 96:]).abs().mean())


def test_summary_excludes_warmup():
    result = summarize([1000] + [200] * 20 + list(range(1, 101)), batch=32)
    assert result["first_wall_ms"] == 1000
    assert result["warmup_ms"] == [200] * 20
    assert result["p50_ms"] == 50.5
    assert result["p95_ms"] == 95
    assert result["windows_per_second"] == pytest.approx(32000 / 50.5)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0, -1])
def test_invalid_timing(bad):
    with pytest.raises(ValueError):
        summarize([1] * 120 + [bad], batch=32)


def test_parity_check():
    ref = torch.tensor([3.0, 4.0])
    assert relative_error(ref, ref) == 0
    assert relative_error(2 * ref, ref) == pytest.approx(1)
    with pytest.raises(ValueError):
        relative_error(ref * float("nan"), ref)


@pytest.mark.parametrize("key", ["output", "loss", "gradient"])
def test_first_step_mismatch(key):
    expected = dict.fromkeys(["output", "loss", "gradient"], torch.ones(1))
    first = dict(expected)
    assert compare(first, expected, False)[1]
    first[key] = torch.tensor([1.01])
    assert not compare(first, expected, False)[1]
    assert compare(first, expected, True)[1]
    first[key] = torch.tensor([2.0])
    assert not compare(first, expected, True)[1]
