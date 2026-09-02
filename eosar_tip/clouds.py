"""Spatiotemporal cloud field over a theater (correlated noise + advection)."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .config import EnvConfig


class CloudField:
    """Coarse lat/lon opacity grid in [0, 1].

    Each step: AR(1) innovation, Gaussian spatial smooth, eastward advection.
    AOI opacity is bilinear sample of the grid — not a privileged per-AOI coin flip.
    """

    def __init__(self, cfg: EnvConfig, rng: np.random.RandomState):
        self.cfg = cfg
        self.rng = rng
        self.lat0, self.lat1 = 18.0, 52.0
        self.lon0, self.lon1 = -15.0, 45.0
        self.nlat, self.nlon = 18, 32
        self.lats = np.linspace(self.lat0, self.lat1, self.nlat)
        self.lons = np.linspace(self.lon0, self.lon1, self.nlon)
        self.dlat = float(self.lats[1] - self.lats[0])
        self.dlon = float(self.lons[1] - self.lons[0])
        self.grid = np.zeros((self.nlat, self.nlon), dtype=np.float64)
        self._kernel = self._make_kernel()

    def _make_kernel(self) -> np.ndarray:
        sig = max(self.cfg.cloud_spatial_sigma_deg, 1e-3)
        hw = max(1, int(3.0 * sig / min(self.dlat, self.dlon)))
        ys = np.arange(-hw, hw + 1) * self.dlat
        xs = np.arange(-hw, hw + 1) * self.dlon
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        k = np.exp(-0.5 * (yy * yy + xx * xx) / (sig * sig))
        k /= k.sum()
        return k

    def reset(self) -> None:
        g = self.cfg.cloud_mean + self.cfg.cloud_std * self.rng.normal(
            size=self.grid.shape
        )
        self.grid = np.clip(self._restore_moments(self._smooth(g)), 0.0, 1.0)
        for _ in range(4):
            self.step()

    def step(self) -> None:
        rho = float(np.clip(self.cfg.cloud_temporal_corr, 0.0, 0.99))
        innov_std = self.cfg.cloud_std * np.sqrt(max(1e-6, 1.0 - rho * rho))
        innov = self.rng.normal(scale=innov_std, size=self.grid.shape)
        nxt = rho * (self.grid - self.cfg.cloud_mean) + self.cfg.cloud_mean + innov
        nxt = self._smooth(nxt)
        nxt = self._restore_moments(nxt)
        shift = self.cfg.cloud_advect_lon_deg / self.dlon
        nxt = self._advect_lon(nxt, shift)
        self.grid = np.clip(nxt, 0.0, 1.0)

    def _smooth(self, g: np.ndarray) -> np.ndarray:
        # Periodic in longitude, reflect in latitude.
        k = self._kernel
        pad_y, pad_x = k.shape[0] // 2, k.shape[1] // 2
        padded = np.pad(g, ((pad_y, pad_y), (0, 0)), mode="reflect")
        padded = np.pad(padded, ((0, 0), (pad_x, pad_x)), mode="wrap")
        out = np.zeros_like(g)
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                out[i, j] = np.sum(padded[i : i + k.shape[0], j : j + k.shape[1]] * k)
        return out

    def _restore_moments(self, g: np.ndarray) -> np.ndarray:
        """Smoothing shrinks variance; put mean/std back so MIXED straddles the EO threshold."""
        m, s = float(g.mean()), float(g.std())
        if s < 1e-6:
            return np.full_like(g, self.cfg.cloud_mean)
        g = self.cfg.cloud_mean + (g - m) * (self.cfg.cloud_std / s)
        return g

    def _advect_lon(self, g: np.ndarray, shift_px: float) -> np.ndarray:
        cols = np.arange(g.shape[1], dtype=np.float64)
        src = (cols - shift_px) % g.shape[1]
        i0 = np.floor(src).astype(int)
        i1 = (i0 + 1) % g.shape[1]
        a = src - i0
        return (1.0 - a) * g[:, i0] + a * g[:, i1]

    def opacity_at(self, lat: float, lon: float) -> float:
        lat = float(np.clip(lat, self.lat0, self.lat1))
        lon = ((float(lon) - self.lon0) % (self.lon1 - self.lon0)) + self.lon0
        fy = (lat - self.lat0) / max(self.dlat, 1e-9)
        fx = (lon - self.lon0) / max(self.dlon, 1e-9)
        y0 = int(np.clip(np.floor(fy), 0, self.nlat - 2))
        x0 = int(np.clip(np.floor(fx), 0, self.nlon - 2))
        ty, tx = fy - y0, fx - x0
        g = self.grid
        v = (
            (1 - ty) * (1 - tx) * g[y0, x0]
            + (1 - ty) * tx * g[y0, x0 + 1]
            + ty * (1 - tx) * g[y0 + 1, x0]
            + ty * tx * g[y0 + 1, x0 + 1]
        )
        return float(np.clip(v, 0.0, 1.0))

    def opacities(self, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        return np.array(
            [self.opacity_at(la, lo) for la, lo in zip(lats, lons)],
            dtype=np.float64,
        )

    def mean(self) -> float:
        return float(self.grid.mean())

    def stats(self) -> Tuple[float, float, float]:
        return float(self.grid.mean()), float(self.grid.min()), float(self.grid.max())
