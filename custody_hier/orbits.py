"""Lightweight Keplerian + J2 two-body propagator and small Δv burns."""

from __future__ import annotations

import numpy as np

MU = 398600.4418  # km^3/s^2
RE = 6378.137  # km
J2 = 1.08262668e-3
OMEGA_EARTH = 7.292115e-5  # rad/s


def _j2_accel(r: np.ndarray) -> np.ndarray:
    x, y, z = r
    r2 = float(np.dot(r, r))
    r1 = np.sqrt(r2)
    r5 = r2 * r2 * r1
    z2 = z * z
    fac = 1.5 * J2 * MU * RE * RE / r5
    return fac * np.array(
        [
            x * (5.0 * z2 / r2 - 1.0),
            y * (5.0 * z2 / r2 - 1.0),
            z * (5.0 * z2 / r2 - 3.0),
        ]
    )


def two_body_j2_accel(r: np.ndarray) -> np.ndarray:
    r1 = np.linalg.norm(r)
    return -MU * r / (r1**3) + _j2_accel(r)


def rk4_step(r: np.ndarray, v: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    def acc(rr, vv):
        return two_body_j2_accel(rr)

    k1v = acc(r, v)
    k1r = v
    k2v = acc(r + 0.5 * dt * k1r, v + 0.5 * dt * k1v)
    k2r = v + 0.5 * dt * k1v
    k3v = acc(r + 0.5 * dt * k2r, v + 0.5 * dt * k2v)
    k3r = v + 0.5 * dt * k2v
    k4v = acc(r + dt * k3r, v + dt * k3v)
    k4r = v + dt * k3v
    r_n = r + (dt / 6.0) * (k1r + 2 * k2r + 2 * k3r + k4r)
    v_n = v + (dt / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
    return r_n, v_n


def eci_from_elements(a_km: float, inc_deg: float, raan_deg: float, m_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Circular orbit, argp=0, true anomaly = mean anomaly."""
    inc = np.deg2rad(inc_deg)
    raan = np.deg2rad(raan_deg)
    nu = np.deg2rad(m_deg)
    n = np.sqrt(MU / a_km**3)
    # Perifocal
    r_pqw = a_km * np.array([np.cos(nu), np.sin(nu), 0.0])
    v_pqw = a_km * n * np.array([-np.sin(nu), np.cos(nu), 0.0])
    cO, sO = np.cos(raan), np.sin(raan)
    ci, si = np.cos(inc), np.sin(inc)
    # R3(Ω) R1(i) R3(ω=0)
    rot = np.array(
        [
            [cO, -sO * ci, sO * si],
            [sO, cO * ci, -cO * si],
            [0.0, si, ci],
        ]
    )
    return rot @ r_pqw, rot @ v_pqw


def eci_to_latlon(r: np.ndarray, t_sec: float) -> tuple[float, float]:
    theta = OMEGA_EARTH * t_sec
    c, s = np.cos(theta), np.sin(theta)
    x, y, z = r
    x_ecef = c * x + s * y
    y_ecef = -s * x + c * y
    r1 = np.linalg.norm(r)
    lat = np.degrees(np.arcsin(np.clip(z / r1, -1.0, 1.0)))
    lon = np.degrees(np.arctan2(y_ecef, x_ecef))
    return float(lat), float(lon)


def rtn_basis(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    rhat = r / np.linalg.norm(r)
    h = np.cross(r, v)
    nhat = h / np.linalg.norm(h)
    that = np.cross(nhat, rhat)
    that = that / np.linalg.norm(that)
    return np.stack([rhat, that, nhat], axis=1)  # columns R,T,N


def apply_dv(r: np.ndarray, v: np.ndarray, dv_rtn_km_s: np.ndarray) -> np.ndarray:
    B = rtn_basis(r, v)
    return v + B @ dv_rtn_km_s


def ang_dist_deg(lat1, lon1, lat2, lon2) -> float:
    dlat = lat2 - lat1
    dlon = ((lon2 - lon1 + 180.0) % 360.0) - 180.0
    return float(np.sqrt(dlat * dlat + dlon * dlon))
