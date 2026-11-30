"""Differentiable, soft variable-projection correction inside a CFM endpoint.

P=I-QQ^T-U diag(gain) U^T is symmetric PSD, NOT an idempotent
projector. The quadratic is r^T P r, not ||P r||^2. All FFTs and
low-rank products stay FP32 outside the neural BF16 autocast context.
"""
import math
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch
from v2_physics import Dipole


class Measurement:
    def __init__(self, condition, spacing, b0, indices, basis):
        assert condition.shape[:2] == (1, 7)
        self.mask = condition[:, 4:5].float()
        self.weight = condition[:, 6:7].float() * self.mask
        self.field = condition[:, 2:3].float()
        self.indices = indices
        self.basis = basis
        self.op = Dipole(condition.shape[-3:], spacing, b0, device=condition.device)
        assert bool(torch.isfinite(condition).all())
        assert float(self.weight.min()) >= 0 and float(self.weight.max()) <= 1.001
        assert indices.numel() == int((self.weight > 0).sum())
        assert torch.equal(indices, torch.nonzero(self.weight.flatten() > 0).flatten())
        # Padding/cropping and masking are contractions. P has norm <=1.
        self.lipschitz_bound = float(self.op.kernel.abs().max().square() * self.weight.max().square())

    def project(self, value):
        selected = value.reshape(-1)[self.indices]
        projected = selected - self.basis @ (self.basis.T @ selected)
        return torch.zeros_like(value).reshape(-1).scatter(0, self.indices, projected).reshape_as(value)

    def energy(self, chi):
        with torch.autocast(chi.device.type, enabled=False):
            residual = self.weight * (self.op.forward(chi.float() * self.mask) - self.field)
            return .5 * (residual * self.project(residual)).sum()

    def gradient(self, chi):
        residual = self.weight * (self.op.forward(chi * self.mask) - self.field)
        return self.mask * self.op.adjoint(self.weight * self.project(residual))

    def correct(self, endpoint, iterations=3, anchor=.1):
        """Three stable gradient steps for E(x)+anchor/2 ||x-endpoint||^2.

        This is a finite learned-network layer, not a converged inverse or
        an exact posterior draw. No fat-reference constraint is inserted.
        """
        assert iterations >= 1 and anchor > 0
        with torch.autocast(endpoint.device.type, enabled=False):
            origin = endpoint.float() * self.mask
            x = origin
            step = .9 / (self.lipschitz_bound + anchor)
            for _ in range(iterations):
                x = (x - step * (self.gradient(x) + anchor * (x-origin))) * self.mask
            return x


class BasisCache:
    """Bounded CPU cache; only the current input's operator lives on GPU."""
    def __init__(self, folder, maximum_bytes=8*1024**3):
        self.folder = Path(folder)
        self.maximum_bytes = maximum_bytes
        self.bytes = 0
        self.values = OrderedDict()

    def measurement(self, row, condition):
        key = row['case']
        if key in self.values:
            arrays = self.values.pop(key)
            self.values[key] = arrays
        else:
            with np.load(self.folder / (key+'.npz')) as saved:
                arrays = (saved['indices'].copy(), saved['basis'].copy())
            size = sum(a.nbytes for a in arrays)
            while self.values and self.bytes+size > self.maximum_bytes:
                _, old = self.values.popitem(last=False)
                self.bytes -= sum(a.nbytes for a in old)
            if size <= self.maximum_bytes:
                self.values[key] = arrays
                self.bytes += size
        indices, basis = [torch.from_numpy(a).to(condition.device) for a in arrays]
        return Measurement(condition, row['spacing_mm'], row['b0'], indices, basis)
