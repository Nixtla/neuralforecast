"""Compare eager and compiled CUDA training on identical NeuralForecast windows."""

import argparse
import json
import math
import os
import statistics
import tempfile
import time
from pathlib import Path

import torch

from neuralforecast.models import NHITS, PatchTST, TSMixerx
from neuralforecast.utils import generate_series

SEED = 42
N_SERIES = 8
INPUT_SIZE, H = 96, 24
WARMUP, MEASURED = 20, 100
MODELS = {"NHITS": NHITS, "TSMixerx": TSMixerx, "PatchTST": PatchTST}


def panel():
    df = generate_series(
        n_series=N_SERIES,
        freq="D",
        min_length=512,
        max_length=512,
        equal_ends=True,
        seed=SEED,
    ).sort_values(["unique_id", "ds"])
    values = torch.tensor(df.y.to_numpy(), dtype=torch.float32).reshape(N_SERIES, -1)
    return values[:, :-H], values[:, -H:]


def prepare_batches(train, held_out, multivariate, batch):
    windows = train.unfold(1, INPUT_SIZE + H, 1)
    test = torch.cat([train[:, -INPUT_SIZE:], held_out], dim=1)
    if multivariate:
        windows = windows.permute(1, 2, 0)
        test = test.T.unsqueeze(0)
    else:
        windows = windows.reshape(-1, INPUT_SIZE + H, 1)
        test = test.unsqueeze(-1)

    generator = torch.Generator().manual_seed(SEED)
    indices = torch.stack(
        [
            torch.randperm(len(windows), generator=generator)[:batch]
            for _ in range(1 + WARMUP + MEASURED)
        ]
    )
    return windows[indices], test


def make_model(name, batch):
    kwargs: dict[str, int | float] = {}
    if name == "TSMixerx":
        kwargs["n_series"] = N_SERIES
    elif name == "PatchTST":
        kwargs.update(dropout=0.0, fc_dropout=0.0)
    return MODELS[name](
        h=H, input_size=INPUT_SIZE, windows_batch_size=batch, random_seed=SEED, **kwargs
    )


def inputs(windows):
    x = windows[:, :INPUT_SIZE]
    return dict(
        insample_y=x,
        insample_mask=torch.ones_like(x),
        futr_exog=None,
        hist_exog=None,
        stat_exog=None,
    )


def train_step(model, forward, optimizer, windows, bf16):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        output = model.loss.domain_map(forward(inputs(windows)))
        loss = model.loss(y=windows[:, INPUT_SIZE:], y_hat=output)
    loss.backward()
    optimizer.step()
    return output.detach(), loss.detach()


def snapshot(model, output, loss):
    grads = [
        p.grad.detach().cpu().reshape(-1)
        for p in model.parameters()
        if p.grad is not None
    ]
    return {"output": output.cpu(), "loss": loss.cpu(), "gradient": torch.cat(grads)}


def relative_error(actual, reference):
    if actual.shape != reference.shape:
        raise ValueError("Mismatched tensor shapes")
    diff = (actual.float() - reference.float()).norm()
    error = diff / reference.float().norm().clamp_min(1e-12)
    if not torch.isfinite(error):
        raise ValueError("Non-finite tensor comparison")
    return error.item()


def summarize(times, batch):
    if len(times) != 1 + WARMUP + MEASURED or not all(
        math.isfinite(t) and t > 0 for t in times
    ):
        raise ValueError("Expected a full run of positive finite wall times")
    steady = times[1 + WARMUP :]
    return dict(
        first_wall_ms=times[0],
        warmup_ms=times[1 : 1 + WARMUP],
        wall_ms=steady,
        p50_ms=statistics.median(steady),
        p95_ms=sorted(steady)[math.ceil(0.95 * len(steady)) - 1],
        windows_per_second=1000 * batch / statistics.mean(steady),
    )


def compare(first, expected, bf16):
    errors = {key: relative_error(first[key], expected[key]) for key in expected}
    # The sign of the MAE gradient changes at zero, so small residuals near
    # zero can amplify BF16 rounding relative to the forward pass.
    passed = (
        errors["output"] <= (0.05 if bf16 else 1e-4)
        and errors["loss"] <= (0.05 if bf16 else 1e-4)
        and errors["gradient"] <= (0.10 if bf16 else 1e-4)
    )
    return errors, passed


def benchmark(name, batch, precision, mode):
    from torch._dynamo.utils import counters, get_compilation_metrics

    bf16 = precision == "bf16"
    if not torch.cuda.is_available() or (
        bf16 and not torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        raise RuntimeError(f"CUDA with {precision} support is required")

    model = make_model(name, batch).train()
    # Keep the initial CPU tensors for the independent eager replay.
    initial = model.state_dict()
    batches, test = prepare_batches(*panel(), model.MULTIVARIATE, batch)
    batches = batches.cuda()
    model.cuda()
    optimizer = model.configure_optimizers()["optimizer"]
    forward = model.forward

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    wall, events, losses = [], [], []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for i, windows in enumerate(batches):
        before = time.perf_counter()
        start.record()
        if i == 0 and mode == "compiled":
            forward = torch.compile(model.forward, backend="inductor")
        output, loss = train_step(model, forward, optimizer, windows, bf16)
        end.record()
        torch.cuda.synchronize()
        wall.append((time.perf_counter() - before) * 1000)
        events.append(start.elapsed_time(end))
        losses.append(loss)
        if i == 0:
            first = snapshot(model, output, loss)

    peak = torch.cuda.max_memory_allocated() / 2**20
    if not torch.isfinite(torch.stack(losses)).all():
        raise ValueError("Non-finite training loss")
    with torch.no_grad():
        # Evaluate both sets of trained weights in eager FP32.
        forecast = model.eval()(inputs(test.cuda()))
        held_out_mae = (forecast.cpu() - test[:, INPUT_SIZE:]).abs().mean().item()

    if not math.isfinite(held_out_mae):
        raise ValueError("Non-finite held-out prediction")

    reference = make_model(name, batch).train()
    reference.load_state_dict(initial)
    reference.cuda()
    ref_optimizer = reference.configure_optimizers()["optimizer"]
    ref = train_step(reference, reference.forward, ref_optimizer, batches[0], bf16)
    expected = snapshot(reference, *ref)
    errors, passed = compare(first, expected, bf16)

    return dict(
        model=name,
        batch=batch,
        precision=precision,
        mode=mode,
        seed=SEED,
        torch_version=torch.__version__,
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),
        **summarize(wall, batch),
        first_event_ms=events[0],
        event_ms=events[-MEASURED:],
        peak_memory_mib=peak,
        graph_breaks=sum(counters["graph_break"].values()),
        recompiles=sum(bool(m.recompile_reason) for m in get_compilation_metrics()),
        held_out_mae=held_out_mae,
        relative_errors=errors,
        parity=passed,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--batch", type=int, choices=[8, 32, 128], required=True)
    parser.add_argument("--precision", choices=["fp32", "bf16"], required=True)
    parser.add_argument("--mode", choices=["eager", "compiled"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
    with tempfile.TemporaryDirectory() as cache:
        for key in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH"):
            os.environ[key] = os.path.join(cache, key)
        result = benchmark(args.model, args.batch, args.precision, args.mode)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not result["parity"]:
        raise SystemExit(f"First-step mismatch: {result['relative_errors']}")
