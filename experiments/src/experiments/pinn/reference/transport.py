"""Решение переноса обратным ходом характеристик."""

from collections.abc import Callable

import numpy as np

type Profile = Callable[[np.ndarray], np.ndarray]


def cosine_foot(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Основание характеристики для x' = cos(pi*x), включая равновесия."""
    center = np.floor(x + 0.5)
    local = x - center
    equilibrium = np.abs(local) == 0.5
    # В каждой полосе tan(pi*(local+1/2)/2) меняется экспоненциально.
    # Логарифмическая переменная и обратное отображение устойчивы у краёв.
    angle = np.pi / 2 * (0.5 - np.abs(local))
    with np.errstate(divide="ignore"):
        log_radius = -np.sign(local) * np.log(np.tan(np.where(equilibrium, 1.0, angle)))
    direction = np.where(np.remainder(center, 2) == 0, 1, -1)
    log_radius -= t * np.pi * direction
    foot = center + np.sign(log_radius) * (0.5 - 2 / np.pi * np.arctan(np.exp(-np.abs(log_radius))))
    return np.where(equilibrium | (t == 0), x, foot)


def transport(
    t: np.ndarray,
    x: np.ndarray,
    initial: Profile,
    *,
    speed: float | None,
    left: float,
    right: float,
    periodic: bool = False,
    inflow: float = 0.0,
) -> np.ndarray:
    """Перенос со скоростью speed или штатной скоростью cos(pi*x).

    Входное граничное значение постоянно, как в конфигурациях проекта.
    """
    if periodic and speed is None and not np.isclose((right - left) / 2, round((right - left) / 2)):
        raise ValueError("periodic cos(pi*x) requires a domain length divisible by 2")
    foot = cosine_foot(t, x) if speed is None else x - speed * t
    if periodic:
        return initial(left + np.remainder(foot - left, right - left))
    return np.where((foot < left) | (foot > right), inflow, initial(foot))
