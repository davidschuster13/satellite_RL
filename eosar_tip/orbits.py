"""Simple circular-Keplerian access: sub-satellite lat/lon vs site distance."""

from __future__ import annotations

import numpy as np

MU = 398600.4418  # km^3/s^2
RE = 6378.137  # km
OMEGA_EARTH = 7.292115e-5  # rad/s


def ang_dist_deg(lat1, lon1, lat2, lon2) -> float:
    dlat = lat2 - lat1
    dlon = ((lon2 - lon1 + 180.0) % 360.0) - 180.0
    return float(np.sqrt(dlat * dlat + dlon * dlon))


def circular_state(
    altitude_km: float,
    inc_deg: float,
    raan_deg: float,
    m_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """ECI position/velocity for a circular orbit (argp = 0)."""
    a = RE + altitude_km
    inc = np.deg2rad(inc_deg)
    raan = np.deg2rad(raan_deg)
    nu = np.deg2rad(m_deg)
    n = np.sqrt(MU / a**3)
    r_pqw = a * np.array([np.cos(nu), np.sin(nu), 0.0])
    v_pqw = a * n * np.array([-np.sin(nu), np.cos(nu), 0.0])
    cO, sO = np.cos(raan), np.sin(raan)
    ci, si = np.cos(inc), np.sin(inc)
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


def mean_motion_deg_per_sec(altitude_km: float) -> float:
    a = RE + altitude_km
    n = np.sqrt(MU / a**3)
    return float(np.degrees(n))


def advance_mean_anomaly(m_deg: float, altitude_km: float, dt_sec: float) -> float:
    return (m_deg + mean_motion_deg_per_sec(altitude_km) * dt_sec) % 360.0


def in_access(sat_lat, sat_lon, site_lat, site_lon, access_deg: float) -> bool:
    return ang_dist_deg(sat_lat, sat_lon, site_lat, site_lon) <= access_deg
