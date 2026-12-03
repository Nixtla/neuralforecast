import pytest
import torch

from neuralforecast.models import MLP

FUSED_CPU = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 4)


def _mlp(**kwargs):
    return MLP(
        h=4,
        input_size=8,
        max_steps=1,
        accelerator="cpu",
        enable_progress_bar=False,
        logger=False,
        **kwargs,
    )


@pytest.mark.skipif(not FUSED_CPU, reason="fused Adam on CPU needs torch >= 2.4")
def test_default_optimizer_is_fused_on_cpu():
    optimizer = _mlp().configure_optimizers()["optimizer"]
    assert isinstance(optimizer, torch.optim.Adam)
    assert optimizer.defaults["fused"] is True


def test_user_optimizer_is_untouched():
    model = _mlp(optimizer=torch.optim.AdamW, optimizer_kwargs={"weight_decay": 0.1})
    optimizer = model.configure_optimizers()["optimizer"]
    assert type(optimizer) is torch.optim.AdamW
    assert optimizer.defaults["weight_decay"] == 0.1
    assert not optimizer.defaults.get("fused")


def test_fallback_when_fused_is_refused(monkeypatch):
    real_adam = torch.optim.Adam
    calls = []

    def fake_adam(params, **kwargs):
        calls.append(kwargs)
        if kwargs.get("fused"):
            raise RuntimeError("fused not supported")
        return real_adam(params, **kwargs)

    monkeypatch.setattr(torch.optim, "Adam", fake_adam)
    optimizer = _mlp().configure_optimizers()["optimizer"]
    assert [bool(c.get("fused")) for c in calls] == [True, False]
    assert not optimizer.defaults.get("fused")


def test_non_float_parameter_skips_fused(monkeypatch):
    model = _mlp()
    model.register_parameter(
        "ints", torch.nn.Parameter(torch.zeros(1, dtype=torch.long), requires_grad=False)
    )
    calls = []
    real_adam = torch.optim.Adam

    def spy(params, **kwargs):
        calls.append(kwargs)
        return real_adam(params, **kwargs)

    monkeypatch.setattr(torch.optim, "Adam", spy)
    model.configure_optimizers()
    assert not any(c.get("fused") for c in calls)
