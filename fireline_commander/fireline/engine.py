"""Stochastic fire engine: many possible fires advanced together on the GPU (falls back to CPU).

Each member stores the ARRIVAL STEP of fire in every cell. From that one map we can derive
burning, burnt-out and affected at any past step, which is what late sensor packets need.

Grid convention: column = east, row (+y) = north. Verified on CAL01 (see reports).
"""
import json
import numpy as np
import pandas as pd
import torch
from .preprocess import CLEAN, REPORTS, N, CELL_M

NEVER = 10_000
DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]   # (d_row, d_col) source -> target
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def shift(x, dr, dc, fill=0):
    """Value at the source cell, seen from each target cell. Nothing wraps round the map edge."""
    out = torch.full_like(x, fill)
    r0, r1, c0, c1 = max(dr, 0), N + min(dr, 0), max(dc, 0), N + min(dc, 0)
    out[..., r0:r1, c0:c1] = x[..., r0 - dr:r1 - dr, c0 - dc:c1 - dc]
    return out


class FireEngine:
    def __init__(self, device=DEVICE):
        self.device = device
        t = pd.read_parquet(CLEAN / "terrain.parquet")
        self.coef = json.loads((REPORTS / "ignition_model.json").read_text())["logistic_equation"]
        g = lambda c: torch.tensor(t[c].to_numpy(float).reshape(N, N), dtype=torch.float32, device=device)
        elev, fuel, moist = g("elevation_m"), g("fuel_density"), g("fuel_moisture")
        self.burnable = g("burnable") > 0
        k, static = self.coef, []
        for dr, dc in DIRS:
            dist = CELL_M * float(np.hypot(dr, dc))
            slope = torch.rad2deg(torch.atan((elev - shift(elev, dr, dc, float("nan"))) / dist))
            z = (k["intercept"] + k["fuel_density"] * fuel + k["moisture"] * moist
                 + k["slope_deg"] * slope + k["distance_m"] * dist)
            static.append(torch.nan_to_num(z, nan=-50.0))
        self.static = torch.stack(static)                                     # [8, N, N]
        self.static_pad = torch.nn.functional.pad(self.static, (1, 1, 1, 1), value=-50.0).flatten(1)
        self.unit = torch.tensor([[dc, dr] for dr, dc in DIRS], dtype=torch.float32, device=device)
        self.unit /= self.unit.norm(dim=1, keepdim=True)

    def start(self, members, cell):
        a = torch.full((members, N, N), NEVER, dtype=torch.int16, device=self.device)
        a[:, cell // N, cell % N] = 0
        return a

    def hazard(self, arrival, step, wind, burn_steps, bias=0.0, wind_gain=1.0):
        """Summed ignition hazard on every cell at `step`.  wind: [M, 2] m/s (east, north)."""
        burning = (arrival <= step) & (step < arrival + burn_steps)
        along = (wind @ self.unit.T) * self.coef["wind_toward_target_ms"] * wind_gain   # [M, 8]
        # Only cells beside a fire matter. A one-cell border catches spread off the map, so no edge checks are needed.
        P, M = N + 2, len(arrival)
        lam = torch.zeros(M * P * P, device=self.device)
        m, r, c = burning.nonzero(as_tuple=True)
        here, cell = (m * P + r + 1) * P + c + 1, (r + 1) * P + c + 1
        maps = torch.is_tensor(bias) and bias.dim() and bias.shape[-1] > 1                # bias differs from cell to cell
        if maps:
            bias = torch.nn.functional.pad(bias.expand(arrival.shape), (1, 1, 1, 1)).reshape(-1)
        elif torch.is_tensor(bias) and bias.dim():
            along = along + bias.reshape(-1, 1)
            bias = 0.0
        for i, (dr, dc) in enumerate(DIRS):
            move = dr * P + dc
            z = self.static_pad[i][cell + move] + along[:, i][m] + (bias[here + move] if maps else bias)
            lam.index_add_(0, here + move, torch.nn.functional.softplus(z))              # -log(1-p) for logistic p
        lam = lam.view(M, P, P)[:, 1:-1, 1:-1]
        return lam * self.burnable

    def step(self, arrival, step, wind, burn_steps, gen=None, blocked=None, **kw):
        """Advance from `step` to `step + 1`, in place."""
        lam = self.hazard(arrival, step, wind, burn_steps, **kw)
        if blocked is not None:
            lam = lam * ~blocked
        fire = torch.rand(lam.shape, device=self.device, generator=gen) < -torch.expm1(-lam)
        arrival[fire & (arrival == NEVER)] = step + 1
        return arrival


def masks(arrival, step, burn_steps):
    affected = arrival <= step
    return affected & (step < arrival + burn_steps), affected
