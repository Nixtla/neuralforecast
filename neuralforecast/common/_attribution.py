"""Gradient attributions for the scalar-per-example forward functions in BaseModel."""

import warnings
from functools import lru_cache

import numpy as np
import torch


@lru_cache(maxsize=16)
def _quadrature(n_steps, method):
    """Cache CPU integration points across horizons, series and output indices."""
    if n_steps < 1:
        raise ValueError("n_steps must be positive.")
    if method == "gausslegendre":
        nodes, weights = np.polynomial.legendre.leggauss(n_steps)
        return torch.from_numpy((nodes + 1) / 2), torch.from_numpy(weights / 2).float()

    if n_steps < 2:
        raise ValueError("Riemann methods require at least two steps.")
    step = 1 / n_steps
    weights = torch.full((n_steps,), step, dtype=torch.float32, device="cpu")
    if method == "riemann_trapezoid":
        # Captum halves the endpoint weights without renormalizing the sum.
        weights[0] *= 0.5
        weights[-1] *= 0.5
        nodes = torch.linspace(0, 1, n_steps, device="cpu", dtype=torch.float32)
    elif method == "riemann_left":
        nodes = torch.linspace(0, 1 - step, n_steps, device="cpu", dtype=torch.float32)
    elif method == "riemann_right":
        nodes = torch.linspace(step, 1, n_steps, device="cpu", dtype=torch.float32)
    elif method == "riemann_middle":
        nodes = torch.linspace(
            step / 2, 1 - step / 2, n_steps, device="cpu", dtype=torch.float32
        )
    else:
        raise ValueError(f"Unknown integration method: {method}")
    return nodes, weights


def _gradients(forward, inputs):
    with torch.enable_grad():
        inputs = tuple(x.detach().requires_grad_() for x in inputs)
        return torch.autograd.grad(forward(*inputs).sum(), inputs)


class InputXGradient:
    def __init__(self, forward):
        self.forward = forward

    def attribute(self, inputs):
        grads = _gradients(self.forward, inputs)
        return tuple(x.detach() * g for x, g in zip(inputs, grads))


class IntegratedGradients:
    def __init__(self, forward):
        self.forward = forward

    @torch.no_grad()
    def attribute(
        self, inputs, n_steps=50, method="gausslegendre", internal_batch_size=None
    ):
        """Integrate along the straight path from zero, batching complete steps."""
        nodes, weights = _quadrature(n_steps, method)
        batch_size = inputs[0].shape[0]
        chunk = n_steps
        if internal_batch_size is not None:
            if internal_batch_size < batch_size:
                warnings.warn(
                    "Internal batch size cannot be less than the number of input examples. "
                    f"Defaulting to internal batch size of {batch_size} equal to the number of examples.",
                    stacklevel=3,
                )
            chunk = max(1, internal_batch_size // batch_size)
        # Round the scaled inputs, not the nodes: early rounding can move a
        # sample across an activation boundary in float16 or bfloat16.
        interpolation_dtype = torch.promote_types(inputs[0].dtype, torch.float32)
        nodes = nodes.to(dtype=interpolation_dtype).to(inputs[0].device)
        weights = weights.to(inputs[0].device)
        totals = [
            torch.zeros_like(x, dtype=torch.promote_types(x.dtype, weights.dtype))
            for x in inputs
        ]
        for start in range(0, n_steps, chunk):
            points = nodes[start : start + chunk]
            # Step-major order keeps each batch together for the model's forward.
            scaled = tuple(
                (points.view(-1, *([1] * x.ndim)) * x).to(x.dtype).flatten(0, 1)
                for x in inputs
            )
            grads = _gradients(self.forward, scaled)
            w = weights[start : start + chunk, None]
            for total, g in zip(totals, grads):
                total.add_((g.reshape(len(points), -1) * w).sum(0).view_as(total))
        return tuple(x * g for x, g in zip(inputs, totals))
